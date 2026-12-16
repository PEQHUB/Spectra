#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include "../scene/section_hit_blob.h"
#include "../scene/section_proxy_slot_view.h"
#include "world_rt_frame_constants.h"

namespace renderer::frame {

// Everything a frame traces of the committed scene: each trace-ready section,
// as a TLAS instance and a section-table row indexed by custom index (its
// slot index), and the sections holding emitters, whose rows locate those
// emitters for the lights pass (shaders/world_rt_lights.comp). The selection
// follows the published changes: a publication of k sections costs O(k log N),
// and nothing walks every resident section or builds a string. One selection
// drives the TLAS, the section table and lighting, so the three always agree.
class WorldRtSceneSelection {
public:
    static constexpr std::uint32_t kAbsent = 0xFFFFFFFFu;

    // Only sections of this dimension, as their slots name it, from the next rebuild
    // on: the scene holds others across a trip. Empty: all of them.
    void select_dimension(std::string dimension) noexcept { dimension_ = std::move(dimension); }
    // Starts over from every slot: a new world, dimension or resource generation.
    void rebuild(scene::NativeSectionProxySlotView slots);
    // Re-evaluates the slots a publication changed.
    void apply(
        scene::NativeSectionProxySlotView slots,
        std::span<const std::uint32_t> changed_slots);
    void clear();

    // Advances with every change; 0 only before the first one.
    std::uint64_t revision() const noexcept { return revision_; }
    // Advances whenever the sections that hold emitters, or one of them,
    // change; never repeats.
    std::uint64_t emitter_revision() const noexcept { return emitter_revision_; }
    std::uint32_t instance_count() const noexcept {
        return static_cast<std::uint32_t>(instances_.size());
    }
    // Sections without valid bounds; they add nothing to bounds().
    std::uint32_t unbounded_count() const noexcept { return unbounded_count_; }
    std::uint32_t required_local_count() const noexcept { return required_local_count_; }
    int quad_count() const noexcept { return quad_count_; }
    // Emitters the selected sections hold.
    std::uint64_t emitter_count() const noexcept { return emitter_count_; }
    // Custom indices of the selected sections that hold emitters.
    std::span<const std::uint32_t> emitter_sections() const noexcept {
        return emitter_sections_;
    }
    // Section-table rows the instances need: the highest custom index + 1.
    std::uint32_t row_count() const noexcept;
    // The union of the selected bounds; 0..1 when there are none.
    WorldRtFrameBounds bounds() const noexcept;
    std::span<const VkAccelerationStructureInstanceKHR> instances() const noexcept {
        return instances_;
    }
    // Custom index of each instance, by instance position: an override's
    // boxes' instance has its section's.
    std::span<const std::uint32_t> instance_custom_indices() const noexcept {
        return custom_index_of_;
    }
    bool contains(std::uint32_t custom_index) const noexcept {
        return custom_index < position_of_.size() && position_of_[custom_index] != kAbsent;
    }
    const scene::GpuSectionHitEntry& row(std::uint32_t custom_index) const {
        return rows_.at(custom_index);
    }
    // The bounds the root of a selected section's light tree holds
    // (scene::SectionHitBlobLayout::light_root).
    const scene::LightTreeBounds& light_root(std::uint32_t custom_index) const {
        return entries_.at(custom_index).light_root;
    }
    // A selected section's merged lights (scene::SectionHitBlobLayout):
    // bytes from its emitters, and how many; none when its faces merge
    // into none.
    struct MergedLights {
        std::uint32_t offset = 0;
        std::uint32_t count = 0;
    };
    MergedLights merged_lights(std::uint32_t custom_index) const {
        return entries_.at(custom_index).merged_lights;
    }

    // Custom indices whose row changed and instance positions whose instance
    // changed after `revision`, possibly repeated. False when the change log
    // no longer reaches back that far: the caller rewrites everything.
    bool changes_since(
        std::uint64_t revision,
        std::vector<std::uint32_t>& rows,
        std::vector<std::uint32_t>& positions) const;

    // The BLAS a selected section's slot holds (the one an override is made
    // from), 0 for a section that is not selected.
    VkDeviceAddress blas_address(std::uint32_t custom_index) const noexcept {
        return contains(custom_index) ? entries_[custom_index].blas : 0;
    }
    // What the BLAS of a selected section's slot names its triangles'
    // opacity by, for a BLAS an override makes of the same triangles; none
    // for a section that is not selected.
    scene::SectionOpacityReference blas_opacity(std::uint32_t custom_index) const noexcept {
        return contains(custom_index) ? entries_[custom_index].opacity : scene::SectionOpacityReference{};
    }
    // A selected section's bounds, in metres; false unless it has valid ones.
    bool section_bounds(std::uint32_t custom_index, float (&min)[3], float (&max)[3]) const noexcept;
    // A selected section's integer section coordinates (16-block units).
    bool section_coord(std::uint32_t custom_index, int (&coord)[3]) const noexcept;
    // Custom index of the selected section at `(sx, sy, sz)`, or `kAbsent`.
    std::uint32_t find_section(int sx, int sy, int sz) const noexcept;

    // A selected section's instance and row replaced by ones derived from its
    // own (the relief surface's carved BLAS, whose row reads the section's
    // own records and more): the instance points at `blas`, the row is `row`,
    // and everything else the selection holds of the section stays its slot's,
    // lights and bounds included, so the emitter revision stays. `boxes`, if
    // not 0, is a BLAS of procedural boxes (its carved blocks), which a
    // second instance holds: the section's, but for its BLAS and its hit
    // records, which start at kBoxesHitRecord. It lasts while the section's
    // slot holds the BLAS `source_blas`: a slot that changes drops it, and so
    // does a section that is no longer selected. False, and nothing changed,
    // for a section that is not selected or holds another BLAS.
    bool set_override(
        std::uint32_t custom_index,
        VkDeviceAddress source_blas,
        VkDeviceAddress blas,
        VkDeviceAddress boxes,
        const scene::GpuSectionHitEntry& row);
    // The hit record of an override's boxes (rtxpt/rtxpt_frame.cpp's
    // procedural hit group), after the triangles'.
    static constexpr std::uint32_t kBoxesHitRecord = 1;
    // The section's own BLAS and row back.
    void clear_override(std::uint32_t custom_index);
    // The BLAS an override of the section points at; 0 for none.
    VkDeviceAddress override_blas(std::uint32_t custom_index) const noexcept {
        const auto found = overrides_.find(custom_index);
        return found == overrides_.end() ? 0 : found->second.blas;
    }
    std::uint32_t override_count() const noexcept { return static_cast<std::uint32_t>(overrides_.size()); }

private:
    struct Override {
        VkDeviceAddress source = 0;
        VkDeviceAddress blas = 0;
        // The boxes' BLAS and the position of their instance; 0 and kAbsent
        // for none.
        VkDeviceAddress boxes = 0;
        std::uint32_t boxes_position = kAbsent;
        // What the override replaces and falls back to: the slot's own row.
        scene::GpuSectionHitEntry row{};
        scene::GpuSectionHitEntry flat_row{};
    };

    struct Change {
        std::uint64_t revision = 0;
        std::uint32_t row = kAbsent;
        std::uint32_t position = kAbsent;
    };

    struct SectionCoordKey {
        int x = 0;
        int y = 0;
        int z = 0;
        bool operator==(const SectionCoordKey&) const = default;
    };

    struct SectionCoordHash {
        std::size_t operator()(const SectionCoordKey& key) const noexcept {
            std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.x)) * 73856093ull;
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.y)) * 19349663ull;
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(key.z)) * 83492791ull;
            return static_cast<std::size_t>(h);
        }
    };

    struct Entry {
        bool bounded = false;
        bool required_local = false;
        VkDeviceAddress blas = 0;
        scene::SectionOpacityReference opacity{};
        int quad_count = 0;
        int coord[3]{};
        float min[3]{};
        float max[3]{};
        scene::LightTreeBounds light_root{};
        MergedLights merged_lights{};
    };

    void evaluate_slot(scene::NativeSectionProxySlotView slots, std::uint32_t slot_index);
    void upsert(
        std::uint32_t custom_index,
        const VkAccelerationStructureInstanceKHR& instance,
        const scene::GpuSectionHitEntry& row,
        const Entry& entry);
    void remove(std::uint32_t custom_index);
    // The override's boxes' instance made to match its section's instance,
    // added or taken out.
    void place_boxes(std::uint32_t custom_index, Override& derived);
    void drop_boxes(Override& derived);
    // Takes the instance at `position` out: the last moves into it.
    void drop_instance(std::uint32_t position);
    void grow_to(std::uint32_t custom_index);
    void add_entry(std::uint32_t custom_index);
    void remove_entry(std::uint32_t custom_index);
    void log(std::uint32_t row, std::uint32_t position);
    void add_emitter_section(std::uint32_t custom_index);
    void remove_emitter_section(std::uint32_t custom_index);

    std::string dimension_;
    std::uint64_t revision_ = 0;
    std::uint64_t emitter_revision_ = 0;
    std::vector<VkAccelerationStructureInstanceKHR> instances_;
    std::vector<std::uint32_t> custom_index_of_;
    std::vector<std::uint32_t> position_of_;
    std::vector<scene::GpuSectionHitEntry> rows_;
    std::vector<Entry> entries_;
    // The few sections that hold one, by custom index.
    std::unordered_map<std::uint32_t, Override> overrides_;
    std::unordered_map<SectionCoordKey, std::uint32_t, SectionCoordHash> coord_to_index_;
    std::uint32_t highest_custom_index_ = kAbsent;
    std::uint32_t unbounded_count_ = 0;
    std::uint32_t required_local_count_ = 0;
    int quad_count_ = 0;
    std::uint64_t emitter_count_ = 0;
    // Sections holding emitters and each one's position there.
    std::vector<std::uint32_t> emitter_sections_;
    std::vector<std::uint32_t> emitter_position_of_;
    // How many selected entries reach each bound value, per side.
    std::map<float, std::uint32_t> bound_sides_[6];
    std::deque<Change> log_;
    // Changes at or before this revision are no longer in the log.
    std::uint64_t log_floor_ = 0;
};

}  // namespace renderer::frame
