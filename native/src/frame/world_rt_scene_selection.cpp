#include "world_rt_scene_selection.h"

#include <algorithm>
#include <cmath>

#include "../scene/section_trace_readiness.h"
#include "../scene/terrain_section_limits.h"

namespace renderer::frame {
namespace {

// The change log keeps this many entries beyond twice the instance count
// before dropping its oldest half.
constexpr std::size_t kLogSlack = 4096;

bool finite_bounds(const float* min, const float* max) noexcept {
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(min[axis]) || !std::isfinite(max[axis])) {
            return false;
        }
    }
    return true;
}

VkAccelerationStructureInstanceKHR make_instance(
    const std::uint32_t custom_index,
    const VkDeviceAddress blas_address,
    const float* transform) {
    VkAccelerationStructureInstanceKHR instance{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 4; ++column) {
            instance.transform.matrix[row][column] = transform[row * 4 + column];
        }
    }
    instance.instanceCustomIndex = custom_index;
    // Every ray sees the scene; particle sheets have a bit of their own
    // (frame/world_rt_particles.h, kWorldRtSceneMask).
    instance.mask = 0x01;
    instance.instanceShaderBindingTableRecordOffset = 0;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference = blas_address;
    return instance;
}

constexpr float kIdentityTransform[12]{
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 1.0f, 0.0f};

}  // namespace

void WorldRtSceneSelection::clear() {
    instances_.clear();
    custom_index_of_.clear();
    position_of_.clear();
    rows_.clear();
    entries_.clear();
    overrides_.clear();
    coord_to_index_.clear();
    unbounded_count_ = 0;
    required_local_count_ = 0;
    quad_count_ = 0;
    emitter_count_ = 0;
    emitter_sections_.clear();
    emitter_position_of_.clear();
    highest_custom_index_ = kAbsent;
    for (std::map<float, std::uint32_t>& side : bound_sides_) {
        side.clear();
    }
    // Revisions never repeat: whoever synced an earlier one rewrites all.
    ++revision_;
    ++emitter_revision_;
    log_.clear();
    log_floor_ = revision_;
}

void WorldRtSceneSelection::rebuild(scene::NativeSectionProxySlotView slots) {
    clear();
    for (std::size_t slot_index = 0; slot_index < slots.size(); ++slot_index) {
        evaluate_slot(slots, static_cast<std::uint32_t>(slot_index));
    }
    log_.clear();
    log_floor_ = revision_;
}

void WorldRtSceneSelection::apply(
    scene::NativeSectionProxySlotView slots,
    const std::span<const std::uint32_t> changed_slots) {
    for (const std::uint32_t slot_index : changed_slots) {
        evaluate_slot(slots, slot_index);
    }
}

void WorldRtSceneSelection::evaluate_slot(
    scene::NativeSectionProxySlotView slots,
    const std::uint32_t slot_index) {
    // Section custom indices end below the frame's own
    // (scene/terrain_section_limits.h).
    if (slot_index >= scene::kEntityFrameCustomIndex) {
        return;
    }
    if (slot_index >= slots.size()
        || !scene::section_proxy_trace_resources_ready(slots[slot_index])
        || (!dimension_.empty() && slots[slot_index].dimension != dimension_)) {
        remove(slot_index);
        return;
    }
    const scene::NativeSectionProxySlot& slot = slots[slot_index];
    Entry entry{};
    entry.required_local = slot.terrain_work_rank.required_local_ring();
    entry.blas = slot.blas.address;
    entry.opacity = slot.blas.opacity;
    entry.quad_count = slot.quad_count;
    entry.coord[0] = slot.section_x;
    entry.coord[1] = slot.section_y;
    entry.coord[2] = slot.section_z;
    entry.min[0] = slot.min_x;
    entry.min[1] = slot.min_y;
    entry.min[2] = slot.min_z;
    entry.max[0] = slot.max_x;
    entry.max[1] = slot.max_y;
    entry.max[2] = slot.max_z;
    entry.bounded = slot.bounds_valid && finite_bounds(entry.min, entry.max);
    entry.light_root = slot.blas.hit_blob.light_root;
    if (slot.blas.hit_blob.merged_light_count > 0) {
        entry.merged_lights = {slot.blas.hit_blob.merged_lights_offset - slot.blas.hit_blob.emitters_offset,
            static_cast<std::uint32_t>(slot.blas.hit_blob.merged_light_count)};
    }
    upsert(
        slot_index,
        make_instance(slot_index, slot.blas.address, kIdentityTransform),
        scene::section_hit_entry(slot.blas.hit_blob_address, slot.blas.hit_blob),
        entry);
}

void WorldRtSceneSelection::grow_to(const std::uint32_t custom_index) {
    if (custom_index < position_of_.size()) {
        return;
    }
    const std::size_t size = static_cast<std::size_t>(custom_index) + 1u;
    position_of_.resize(size, kAbsent);
    rows_.resize(size);
    entries_.resize(size);
    emitter_position_of_.resize(size, kAbsent);
}

void WorldRtSceneSelection::upsert(
    const std::uint32_t custom_index,
    const VkAccelerationStructureInstanceKHR& instance,
    const scene::GpuSectionHitEntry& row,
    const Entry& entry) {
    grow_to(custom_index);
    std::uint32_t position = position_of_[custom_index];
    if (position == kAbsent) {
        position = static_cast<std::uint32_t>(instances_.size());
        instances_.push_back(instance);
        custom_index_of_.push_back(custom_index);
        position_of_[custom_index] = position;
        if (highest_custom_index_ == kAbsent || custom_index > highest_custom_index_) {
            highest_custom_index_ = custom_index;
        }
    } else {
        instances_[position] = instance;
        remove_entry(custom_index);
    }
    rows_[custom_index] = row;
    entries_[custom_index] = entry;
    add_entry(custom_index);
    ++revision_;
    log(custom_index, position);
    // A slot that still holds the BLAS an override was made from keeps it; any
    // other has outgrown it.
    const auto derived = overrides_.find(custom_index);
    if (derived != overrides_.end()) {
        if (derived->second.source == entry.blas) {
            derived->second.flat_row = row;
            instances_[position].accelerationStructureReference = derived->second.blas;
            rows_[custom_index] = derived->second.row;
            place_boxes(custom_index, derived->second);
        } else {
            drop_boxes(derived->second);
            overrides_.erase(derived);
        }
    }
}

bool WorldRtSceneSelection::section_bounds(
    const std::uint32_t custom_index, float (&min)[3], float (&max)[3]) const noexcept {
    if (!contains(custom_index) || !entries_[custom_index].bounded) {
        return false;
    }
    for (int axis = 0; axis < 3; ++axis) {
        min[axis] = entries_[custom_index].min[axis];
        max[axis] = entries_[custom_index].max[axis];
    }
    return true;
}

bool WorldRtSceneSelection::section_coord(
    const std::uint32_t custom_index, int (&coord)[3]) const noexcept {
    if (!contains(custom_index)) {
        return false;
    }
    for (int axis = 0; axis < 3; ++axis) {
        coord[axis] = entries_[custom_index].coord[axis];
    }
    return true;
}

std::uint32_t WorldRtSceneSelection::find_section(const int sx, const int sy, const int sz) const noexcept {
    const auto found = coord_to_index_.find(SectionCoordKey{sx, sy, sz});
    return found == coord_to_index_.end() ? kAbsent : found->second;
}

bool WorldRtSceneSelection::set_override(
    const std::uint32_t custom_index,
    const VkDeviceAddress source_blas,
    const VkDeviceAddress blas,
    const VkDeviceAddress boxes,
    const scene::GpuSectionHitEntry& row) {
    if (blas == 0 || !contains(custom_index) || entries_[custom_index].blas != source_blas) {
        return false;
    }
    const auto [derived, inserted] = overrides_.try_emplace(custom_index);
    if (inserted) {
        derived->second.flat_row = rows_[custom_index];
    }
    derived->second.source = source_blas;
    derived->second.blas = blas;
    derived->second.boxes = boxes;
    derived->second.row = row;
    const std::uint32_t position = position_of_[custom_index];
    instances_[position].accelerationStructureReference = blas;
    rows_[custom_index] = row;
    ++revision_;
    log(custom_index, position);
    place_boxes(custom_index, derived->second);
    return true;
}

void WorldRtSceneSelection::clear_override(const std::uint32_t custom_index) {
    const auto derived = overrides_.find(custom_index);
    if (derived == overrides_.end()) {
        return;
    }
    ++revision_;
    if (contains(custom_index)) {
        const std::uint32_t position = position_of_[custom_index];
        instances_[position].accelerationStructureReference = entries_[custom_index].blas;
        rows_[custom_index] = derived->second.flat_row;
        log(custom_index, position);
    }
    drop_boxes(derived->second);
    overrides_.erase(derived);
}

void WorldRtSceneSelection::place_boxes(const std::uint32_t custom_index, Override& derived) {
    if (derived.boxes == 0) {
        drop_boxes(derived);
        return;
    }
    VkAccelerationStructureInstanceKHR instance = instances_[position_of_[custom_index]];
    instance.accelerationStructureReference = derived.boxes;
    instance.instanceShaderBindingTableRecordOffset = kBoxesHitRecord;
    if (derived.boxes_position == kAbsent) {
        derived.boxes_position = static_cast<std::uint32_t>(instances_.size());
        instances_.push_back(instance);
        custom_index_of_.push_back(custom_index);
    } else {
        instances_[derived.boxes_position] = instance;
    }
    log(kAbsent, derived.boxes_position);
}

void WorldRtSceneSelection::drop_boxes(Override& derived) {
    if (derived.boxes_position == kAbsent) {
        return;
    }
    const std::uint32_t position = derived.boxes_position;
    derived.boxes_position = kAbsent;
    drop_instance(position);
}

void WorldRtSceneSelection::drop_instance(const std::uint32_t position) {
    const std::uint32_t last = static_cast<std::uint32_t>(instances_.size() - 1u);
    if (position != last) {
        const std::uint32_t moved = custom_index_of_[last];
        instances_[position] = instances_[last];
        custom_index_of_[position] = moved;
        if (position_of_[moved] == last) {
            position_of_[moved] = position;
        } else {
            // The last is an override's boxes.
            const auto derived = overrides_.find(moved);
            if (derived != overrides_.end()) {
                derived->second.boxes_position = position;
            }
        }
    }
    instances_.pop_back();
    custom_index_of_.pop_back();
    log(kAbsent, position);
}

void WorldRtSceneSelection::remove(const std::uint32_t custom_index) {
    if (!contains(custom_index)) {
        return;
    }
    ++revision_;
    // The row goes too, so the section tables zero it.
    log(custom_index, kAbsent);
    const auto derived = overrides_.find(custom_index);
    if (derived != overrides_.end()) {
        drop_boxes(derived->second);
        overrides_.erase(derived);
    }
    remove_entry(custom_index);
    drop_instance(position_of_[custom_index]);
    position_of_[custom_index] = kAbsent;
    entries_[custom_index] = {};
    rows_[custom_index] = {};
    if (custom_index == highest_custom_index_) {
        while (highest_custom_index_ != kAbsent && position_of_[highest_custom_index_] == kAbsent) {
            highest_custom_index_ = highest_custom_index_ == 0 ? kAbsent : highest_custom_index_ - 1u;
        }
    }
}

void WorldRtSceneSelection::add_emitter_section(const std::uint32_t custom_index) {
    const std::uint32_t position = static_cast<std::uint32_t>(emitter_sections_.size());
    emitter_sections_.push_back(custom_index);
    emitter_position_of_[custom_index] = position;
    ++emitter_revision_;
}

void WorldRtSceneSelection::remove_emitter_section(const std::uint32_t custom_index) {
    const std::uint32_t position = emitter_position_of_[custom_index];
    const std::uint32_t moved = emitter_sections_.back();
    emitter_sections_[position] = moved;
    emitter_position_of_[moved] = position;
    emitter_sections_.pop_back();
    emitter_position_of_[custom_index] = kAbsent;
    ++emitter_revision_;
}

void WorldRtSceneSelection::add_entry(const std::uint32_t custom_index) {
    const Entry& entry = entries_[custom_index];
    coord_to_index_[SectionCoordKey{entry.coord[0], entry.coord[1], entry.coord[2]}] = custom_index;
    quad_count_ += entry.quad_count;
    const std::int32_t emitters = rows_[custom_index].emitter_count;
    emitter_count_ += static_cast<std::uint64_t>(std::max(0, emitters));
    if (emitters > 0) {
        add_emitter_section(custom_index);
    }
    if (entry.required_local) {
        ++required_local_count_;
    }
    if (!entry.bounded) {
        ++unbounded_count_;
        return;
    }
    for (int axis = 0; axis < 3; ++axis) {
        ++bound_sides_[axis][entry.min[axis]];
        ++bound_sides_[axis + 3][entry.max[axis]];
    }
}

void WorldRtSceneSelection::remove_entry(const std::uint32_t custom_index) {
    const Entry& entry = entries_[custom_index];
    const auto coord_it = coord_to_index_.find(SectionCoordKey{entry.coord[0], entry.coord[1], entry.coord[2]});
    if (coord_it != coord_to_index_.end() && coord_it->second == custom_index) {
        coord_to_index_.erase(coord_it);
    }
    quad_count_ -= entry.quad_count;
    emitter_count_ -= static_cast<std::uint64_t>(std::max(0, rows_[custom_index].emitter_count));
    if (emitter_position_of_[custom_index] != kAbsent) {
        remove_emitter_section(custom_index);
    }
    if (entry.required_local) {
        --required_local_count_;
    }
    if (!entry.bounded) {
        --unbounded_count_;
        return;
    }
    for (int axis = 0; axis < 3; ++axis) {
        const float values[2] = {entry.min[axis], entry.max[axis]};
        for (int side = 0; side < 2; ++side) {
            std::map<float, std::uint32_t>& counts = bound_sides_[axis + side * 3];
            const auto found = counts.find(values[side]);
            if (found != counts.end() && --found->second == 0) {
                counts.erase(found);
            }
        }
    }
}

void WorldRtSceneSelection::log(const std::uint32_t row, const std::uint32_t position) {
    log_.push_back(Change{revision_, row, position});
    if (log_.size() > instances_.size() * 2u + kLogSlack) {
        const std::size_t keep = instances_.size() + kLogSlack / 2u;
        while (log_.size() > keep) {
            log_floor_ = log_.front().revision;
            log_.pop_front();
        }
    }
}

std::uint32_t WorldRtSceneSelection::row_count() const noexcept {
    return highest_custom_index_ == kAbsent ? 0u : highest_custom_index_ + 1u;
}

WorldRtFrameBounds WorldRtSceneSelection::bounds() const noexcept {
    WorldRtFrameBounds bounds{};
    if (bound_sides_[0].empty()) {
        return bounds;
    }
    bounds.min_x = bound_sides_[0].begin()->first;
    bounds.min_y = bound_sides_[1].begin()->first;
    bounds.min_z = bound_sides_[2].begin()->first;
    bounds.max_x = bound_sides_[3].rbegin()->first;
    bounds.max_y = bound_sides_[4].rbegin()->first;
    bounds.max_z = bound_sides_[5].rbegin()->first;
    return bounds;
}

bool WorldRtSceneSelection::changes_since(
    const std::uint64_t revision,
    std::vector<std::uint32_t>& rows,
    std::vector<std::uint32_t>& positions) const {
    rows.clear();
    positions.clear();
    if (revision < log_floor_) {
        return false;
    }
    const auto first = std::upper_bound(
        log_.begin(),
        log_.end(),
        revision,
        [](const std::uint64_t value, const Change& change) {
            return value < change.revision;
        });
    for (auto change = first; change != log_.end(); ++change) {
        if (change->row != kAbsent) {
            rows.push_back(change->row);
        }
        if (change->position != kAbsent) {
            positions.push_back(change->position);
        }
    }
    return true;
}

}  // namespace renderer::frame
