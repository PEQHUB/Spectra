#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <vector>

#include "../frame/world_rt_scene_selection.h"
#include "../scene/section_trace_readiness.h"
#include "test_support.h"
#include "world_rt_frame_residency_test_support.h"

namespace {

using renderer::frame::WorldRtSceneSelection;
using renderer::scene::GpuSectionHitEntry;
using renderer::scene::NativeSectionProxySlot;
using renderer::tests::require;
using renderer::tests::require_equal;
using renderer::tests::require_equal_u64;

struct Lcg {
    std::uint64_t state = 0x9E3779B97F4A7C15ull;

    std::uint32_t next(const std::uint32_t bound) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>((state >> 33) % bound);
    }
};

void place(NativeSectionProxySlot& slot, const int x, const int y, const int z) {
    slot.section_x = x;
    slot.section_y = y;
    slot.section_z = z;
    slot.min_x = static_cast<float>(x * 16);
    slot.min_y = static_cast<float>(y * 16);
    slot.min_z = static_cast<float>(z * 16);
    slot.max_x = slot.min_x + 16.0f;
    slot.max_y = slot.min_y + 16.0f;
    slot.max_z = slot.min_z + 16.0f;
}

void give_blas(NativeSectionProxySlot& slot, const std::uint64_t serial) {
    slot.blas.address = 0x100000u + serial * 0x100u;
    slot.blas.hit_blob_address = 0x9000000u + serial * 0x1000u;
    slot.blas.hit_blob.size = 256;
    slot.blas.hit_blob.uvs_offset = 64;
    slot.blas.hit_blob.quad_count = 1;
    slot.blas.hit_blob.emitters_offset = 128;
    slot.blas.hit_blob.emitter_count = static_cast<std::int32_t>(serial % 3u);
}

NativeSectionProxySlot ready_slot(const std::uint64_t serial, const int x, const int y, const int z) {
    NativeSectionProxySlot slot =
        renderer::tests::world_rt_proxy_slot("section", "source", "payload");
    renderer::tests::mark_ready_for_world_frame_selection(slot, 0x100000u + serial * 0x100u, 1, 1);
    give_blas(slot, serial);
    place(slot, x, y, z);
    require(renderer::scene::section_proxy_trace_resources_ready(slot), "fixture slot is trace-ready");
    return slot;
}

void set_required_local(NativeSectionProxySlot& slot, const bool required) {
    if (required) {
        slot.terrain_work_rank.flags |= renderer::seam::kTerrainWorkFlagRequiredLocalRing;
    } else {
        slot.terrain_work_rank.flags &= ~renderer::seam::kTerrainWorkFlagRequiredLocalRing;
    }
}

// One publication: a few slots change, appear or leave. Returns the changed
// slot indices the way a committed generation reports them.
std::vector<std::uint32_t> publish_random_changes(
    std::vector<NativeSectionProxySlot>& slots,
    Lcg& random,
    std::uint64_t& serial) {
    std::vector<std::uint32_t> changed;
    const std::uint32_t changes = 1 + random.next(6);
    for (std::uint32_t change = 0; change < changes; ++change) {
        const std::uint32_t kind = random.next(8);
        if (kind == 0 || slots.empty()) {
            slots.push_back(ready_slot(++serial, static_cast<int>(random.next(9)) - 4, 0, 0));
            changed.push_back(static_cast<std::uint32_t>(slots.size() - 1u));
            continue;
        }
        if (kind == 1 && slots.size() > 4) {
            const std::size_t keep = slots.size() - 1u - random.next(3);
            for (std::size_t index = keep; index < slots.size(); ++index) {
                changed.push_back(static_cast<std::uint32_t>(index));
            }
            slots.resize(keep);
            continue;
        }
        const std::uint32_t index = random.next(static_cast<std::uint32_t>(slots.size()));
        NativeSectionProxySlot& slot = slots[index];
        switch (kind) {
            case 2:
                slot.blas.built = !slot.blas.built;
                break;
            case 3:
                place(
                    slot,
                    static_cast<int>(random.next(17)) - 8,
                    static_cast<int>(random.next(9)) - 4,
                    static_cast<int>(random.next(17)) - 8);
                break;
            case 4:
                give_blas(slot, ++serial);
                break;
            case 5:
                slot.bounds_valid = !slot.bounds_valid;
                break;
            case 6:
                set_required_local(slot, !slot.terrain_work_rank.required_local_ring());
                break;
            default:
                slot.active = !slot.active;
                break;
        }
        changed.push_back(index);
    }
    return changed;
}

// The selection must hold exactly the trace-ready slots, with their
// instances, rows, bounds and counts, whatever order the changes came in.
void require_selection_matches_slots(
    const WorldRtSceneSelection& selection,
    const std::vector<NativeSectionProxySlot>& slots) {
    std::uint32_t ready = 0;
    std::uint32_t unbounded = 0;
    std::uint32_t required_local = 0;
    std::uint32_t rows = 0;
    std::uint64_t emitters = 0;
    int quads = 0;
    bool bounded_any = false;
    renderer::frame::WorldRtFrameBounds bounds{};
    for (std::uint32_t index = 0; index < slots.size(); ++index) {
        const NativeSectionProxySlot& slot = slots[index];
        const bool expected = renderer::scene::section_proxy_trace_resources_ready(slot);
        require(selection.contains(index) == expected, "selection holds exactly the trace-ready slots");
        if (!expected) {
            continue;
        }
        ++ready;
        rows = index + 1u;
        quads += slot.quad_count;
        emitters += static_cast<std::uint64_t>(slot.blas.hit_blob.emitter_count);
        required_local += slot.terrain_work_rank.required_local_ring() ? 1u : 0u;
        const GpuSectionHitEntry row =
            renderer::scene::section_hit_entry(slot.blas.hit_blob_address, slot.blas.hit_blob);
        const bool listed = std::count(
            selection.emitter_sections().begin(),
            selection.emitter_sections().end(),
            index) == 1;
        require(listed == (row.emitter_count > 0), "the emitter list holds each section with emitters once");
        require(
            std::memcmp(&selection.row(index), &row, sizeof(row)) == 0,
            "a selected slot's row holds its hit records");
        if (!slot.bounds_valid) {
            ++unbounded;
            continue;
        }
        if (!bounded_any) {
            bounds = {slot.min_x, slot.min_y, slot.min_z, slot.max_x, slot.max_y, slot.max_z};
            bounded_any = true;
        }
        bounds.min_x = std::min(bounds.min_x, slot.min_x);
        bounds.min_y = std::min(bounds.min_y, slot.min_y);
        bounds.min_z = std::min(bounds.min_z, slot.min_z);
        bounds.max_x = std::max(bounds.max_x, slot.max_x);
        bounds.max_y = std::max(bounds.max_y, slot.max_y);
        bounds.max_z = std::max(bounds.max_z, slot.max_z);
    }
    require_equal_u64(selection.instance_count(), ready, "one instance per trace-ready slot");
    require_equal_u64(selection.unbounded_count(), unbounded, "unbounded sections are counted");
    require_equal_u64(selection.required_local_count(), required_local, "required-local sections are counted");
    require_equal_u64(selection.row_count(), rows, "rows reach the highest selected slot");
    require_equal(selection.quad_count(), quads, "quad count is the selected slots' sum");
    require_equal_u64(selection.emitter_count(), emitters, "emitter count is the selected slots' sum");
    for (const std::uint32_t custom_index : selection.emitter_sections()) {
        require(
            selection.contains(custom_index) && selection.row(custom_index).emitter_count > 0,
            "the emitter list holds only selected sections with emitters");
    }
    const renderer::frame::WorldRtFrameBounds actual = selection.bounds();
    require(
        actual.min_x == bounds.min_x && actual.min_y == bounds.min_y && actual.min_z == bounds.min_z
            && actual.max_x == bounds.max_x && actual.max_y == bounds.max_y
            && actual.max_z == bounds.max_z,
        "bounds are the union of the selected bounded slots");
    for (std::uint32_t position = 0; position < selection.instance_count(); ++position) {
        const std::uint32_t custom_index = selection.instance_custom_indices()[position];
        const VkAccelerationStructureInstanceKHR& instance = selection.instances()[position];
        require(instance.instanceCustomIndex == custom_index, "an instance carries its slot index");
        require(
            custom_index < slots.size()
                && instance.accelerationStructureReference == slots[custom_index].blas.address,
            "an instance references its slot's BLAS");
    }
}

void test_publications_applied_one_by_one_match_their_slots() {
    Lcg random{};
    std::uint64_t serial = 0;
    std::vector<NativeSectionProxySlot> slots;
    for (int index = 0; index < 24; ++index) {
        slots.push_back(ready_slot(++serial, index % 7 - 3, index % 3, index / 7));
    }
    WorldRtSceneSelection selection;
    selection.rebuild(slots);
    require_selection_matches_slots(selection, slots);

    for (int publication = 0; publication < 400; ++publication) {
        const std::uint64_t revision = selection.revision();
        const std::vector<std::uint32_t> changed = publish_random_changes(slots, random, serial);
        selection.apply(slots, changed);
        require(selection.revision() >= revision, "revisions never go back");
        require_selection_matches_slots(selection, slots);
    }

    std::vector<std::uint32_t> rows;
    std::vector<std::uint32_t> positions;
    require(
        selection.changes_since(selection.revision(), rows, positions)
            && rows.empty() && positions.empty(),
        "nothing changed since the current revision");
}

// A copy of what one submit slot's instance buffer and section table hold.
// What one submit slot holds: its TLAS instances and section table.
struct SlotMirror {
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::vector<GpuSectionHitEntry> rows;
    std::uint64_t revision = 0;
    std::uint32_t full_rewrites = 0;
};

void sync(SlotMirror& mirror, const WorldRtSceneSelection& selection) {
    std::vector<std::uint32_t> rows;
    std::vector<std::uint32_t> positions;
    const bool incremental = selection.changes_since(mirror.revision, rows, positions);
    mirror.instances.resize(std::max<std::size_t>(mirror.instances.size(), selection.instance_count()));
    mirror.rows.resize(std::max<std::size_t>(mirror.rows.size(), selection.row_count()));
    if (!incremental) {
        ++mirror.full_rewrites;
        for (std::uint32_t position = 0; position < selection.instance_count(); ++position) {
            mirror.instances[position] = selection.instances()[position];
            const std::uint32_t custom_index = selection.instance_custom_indices()[position];
            mirror.rows[custom_index] = selection.row(custom_index);
        }
    } else {
        for (const std::uint32_t position : positions) {
            if (position < selection.instance_count()) {
                mirror.instances[position] = selection.instances()[position];
            }
        }
        for (const std::uint32_t custom_index : rows) {
            if (selection.contains(custom_index)) {
                mirror.rows[custom_index] = selection.row(custom_index);
            }
        }
    }
    mirror.revision = selection.revision();
}

void require_mirror_matches(const SlotMirror& mirror, const WorldRtSceneSelection& selection) {
    for (std::uint32_t position = 0; position < selection.instance_count(); ++position) {
        require(
            std::memcmp(
                &mirror.instances[position],
                &selection.instances()[position],
                sizeof(VkAccelerationStructureInstanceKHR)) == 0,
            "a synced instance buffer holds the selection's instances");
        const std::uint32_t custom_index = selection.instance_custom_indices()[position];
        require(
            std::memcmp(&mirror.rows[custom_index], &selection.row(custom_index), sizeof(GpuSectionHitEntry))
                == 0,
            "a synced section table holds the selection's rows");
    }
}

void test_slot_buffers_synced_from_the_change_log_match_the_selection() {
    Lcg random{};
    std::uint64_t serial = 0;
    std::vector<NativeSectionProxySlot> slots;
    for (int index = 0; index < 32; ++index) {
        slots.push_back(ready_slot(++serial, index % 5, 0, index / 5));
    }

    WorldRtSceneSelection selection;
    selection.rebuild(slots);
    SlotMirror every_frame;
    SlotMirror rarely;
    for (int frame = 0; frame < 300; ++frame) {
        // Sections come, change and go, enough of them each frame that a
        // buffer synced every 150 frames is beyond the change log.
        for (int publication = 0; publication < 24; ++publication) {
            selection.apply(slots, publish_random_changes(slots, random, serial));
        }

        sync(every_frame, selection);
        require_mirror_matches(every_frame, selection);
        if (frame == 0 || frame % 150 == 149) {
            sync(rarely, selection);
            require_mirror_matches(rarely, selection);
        }
    }
    require_equal_u64(every_frame.full_rewrites, 1, "a buffer synced every frame is rewritten whole once");
    require(rarely.full_rewrites > 1, "a buffer the change log no longer reaches is rewritten whole");
}

// A section's instance and row replaced by a derived BLAS and row (the relief
// surface's carved section) reach every submit slot's buffers through the
// change log, last while the slot holds the BLAS they were made from, and leave
// the section's lights as its slot's.
void test_an_override_lasts_while_its_slot_holds_the_blas_it_was_made_from() {
    std::uint64_t serial = 0;
    std::vector<NativeSectionProxySlot> slots;
    for (int index = 0; index < 4; ++index) {
        slots.push_back(ready_slot(++serial, index, 0, 0));
    }
    WorldRtSceneSelection selection;
    selection.rebuild(slots);
    SlotMirror mirror;
    sync(mirror, selection);

    const std::uint32_t section = 2;
    const VkDeviceAddress source = selection.blas_address(section);
    require_equal_u64(source, slots[section].blas.address, "the selection names the BLAS of a section's slot");
    GpuSectionHitEntry derived = selection.row(section);
    derived.sprite_records = 0xABC000u;
    derived.sprite_record_count = 3;
    const VkDeviceAddress derived_blas = 0xD000000u;
    const VkDeviceAddress boxes_blas = 0xE000000u;
    const std::uint64_t emitter_revision = selection.emitter_revision();

    require(!selection.set_override(section, source + 0x10u, derived_blas, boxes_blas, derived),
        "an override made from another BLAS than the slot's is refused");
    require(!selection.set_override(9, source, derived_blas, boxes_blas, derived),
        "a section that is not selected has none");
    require(!selection.set_override(section, source, 0, boxes_blas, derived), "an override without a BLAS is refused");
    require_equal_u64(selection.override_count(), 0, "a refused override changes nothing");

    require(selection.set_override(section, source, derived_blas, boxes_blas, derived),
        "an override of the slot's own BLAS is made");
    require_equal_u64(selection.override_blas(section), derived_blas, "the override names its BLAS");
    require_equal_u64(selection.emitter_revision(), emitter_revision, "the section's lights stay as they were");
    sync(mirror, selection);
    require_mirror_matches(mirror, selection);
    require(selection.row(section).sprite_record_count == 3, "the row of the section is the override's");
    require_equal_u64(selection.blas_address(section), source, "the slot's BLAS is still the one it was made from");
    require_equal_u64(selection.instance_count(), 5, "the override's boxes have an instance of their own");
    for (std::uint32_t position = 0; position < selection.instance_count(); ++position) {
        const std::uint32_t custom_index = selection.instance_custom_indices()[position];
        const VkAccelerationStructureInstanceKHR& instance = selection.instances()[position];
        const bool boxes = instance.instanceShaderBindingTableRecordOffset == WorldRtSceneSelection::kBoxesHitRecord;
        require_equal_u64(instance.accelerationStructureReference,
            custom_index != section ? slots[custom_index].blas.address : (boxes ? boxes_blas : derived_blas),
            "only the overridden section's instances point at the derived BLASes, its boxes' at their hit record");
    }

    // Publications that leave the slot's BLAS keep it, whichever slot they name.
    selection.apply(slots, std::vector<std::uint32_t>{section, 0});
    require_equal_u64(selection.override_blas(section), derived_blas, "the slot's BLAS unchanged keeps the override");
    require(selection.row(section).sprite_record_count == 3, "and its row");

    // The slot's own row, made again, is what the override falls back to.
    selection.clear_override(section);
    require_equal_u64(selection.override_count(), 0, "a cleared override is gone");
    require_equal_u64(selection.instance_count(), 4, "and its boxes' instance");
    sync(mirror, selection);
    require_mirror_matches(mirror, selection);
    require(selection.row(section).sprite_record_count == 0, "the section's own row is back");

    // A slot that holds another BLAS has outgrown it.
    require(selection.set_override(section, source, derived_blas, boxes_blas, derived), "made again");
    give_blas(slots[section], ++serial);
    selection.apply(slots, std::vector<std::uint32_t>{section});
    require_equal_u64(selection.override_count(), 0, "a slot with a new BLAS drops the override");
    sync(mirror, selection);
    require_mirror_matches(mirror, selection);
    require_equal_u64(selection.instances()[0].accelerationStructureReference, slots[0].blas.address,
        "the other instances are their slots'");
    require_equal_u64(selection.instance_count(), 4, "the dropped override's boxes went with it");

    // And a section that is no longer selected has none.
    require(selection.set_override(section, selection.blas_address(section), derived_blas, boxes_blas, derived),
        "made once more");
    slots[section].active = false;
    selection.apply(slots, std::vector<std::uint32_t>{section});
    require(!selection.contains(section), "the section left the selection");
    require_equal_u64(selection.override_count(), 0, "and took its override with it");
    require_equal_u64(selection.instance_count(), 3, "and both its instances");
    sync(mirror, selection);
    require_mirror_matches(mirror, selection);
}

}  // namespace

// The scene holds other dimensions across a trip; a frame sees its own.
void test_only_the_selected_dimension_is_selected() {
    std::uint64_t serial = 0;
    std::vector<NativeSectionProxySlot> slots;
    for (int index = 0; index < 6; ++index) {
        slots.push_back(ready_slot(++serial, index, 0, 0));
        slots.back().dimension = index % 2 == 0 ? "a" : "b";
    }
    WorldRtSceneSelection selection;
    selection.rebuild(slots);
    require_equal(static_cast<int>(selection.instance_count()), 6, "no dimension chosen selects them all");
    selection.select_dimension("a");
    selection.rebuild(slots);
    require_equal(static_cast<int>(selection.instance_count()), 3, "a dimension's sections alone");
    require(selection.contains(0) && !selection.contains(1), "by the dimension its slot names");
    const std::vector<std::uint32_t> changed = {1, 2};
    selection.apply(slots, changed);
    require_equal(static_cast<int>(selection.instance_count()), 3, "a publication of another dimension adds nothing");
    selection.select_dimension("b");
    selection.rebuild(slots);
    require(selection.contains(1) && !selection.contains(0), "the way back selects the other");
}

int main() {
    try {
        test_publications_applied_one_by_one_match_their_slots();
        test_slot_buffers_synced_from_the_change_log_match_the_selection();
        test_an_override_lasts_while_its_slot_holds_the_blas_it_was_made_from();
        test_only_the_selected_dimension_is_selected();
        std::cout << "world_rt_scene_selection_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "world_rt_scene_selection_tests failed: " << error.what() << "\n";
        return 1;
    }
}
