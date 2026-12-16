#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "seam/terrain_work_rank.h"

namespace renderer::scene_async {

struct SectionCompileDesired {
    std::string dimension;
    std::string section_key;
    std::string identity_key;
    // The packet dimension hash `dimension` is the text of.
    std::uint64_t dimension_hash = 0;
    std::uint64_t world_generation = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t section_generation = 0;
    std::uint64_t sequence_id = 0;
    std::uint64_t content_hash = 0;
    int section_x = 0;
    int section_y = 0;
    int section_z = 0;
    // The section's key in the terrain store (scene/terrain_store.h).
    std::uint64_t terrain_key = 0;
    // Nearness to the client's view centre when the section was demanded.
    renderer::seam::TerrainWorkRank base_terrain_work_rank{};
};

struct SectionCompileUpdateResult {
    bool accepted = false;
    bool changed = false;
    bool already_satisfied = false;
    bool stale = false;
    bool capacity_full = false;
};

struct SectionCompileClaim : SectionCompileDesired {
    std::uint64_t journal_revision = 0;
    std::uint64_t claim_id = 0;
    std::uint64_t retry_epoch = 0;
    // Nearness to the camera the claim was taken for (else the base rank);
    // orders the ready queue.
    renderer::seam::TerrainWorkRank terrain_work_rank{};
};

// The camera section claims work outward from.
struct SectionCompileCamera {
    // Changes with every camera the render thread publishes.
    std::uint64_t sequence = 0;
    std::uint64_t dimension_hash = 0;
    int section_x = 0;
    int section_y = 0;
    int section_z = 0;
    int required_local_radius_chunks = 0;
    // The residency horizon: debt in columns more than this many chunks
    // (Chebyshev) from the camera waits, since the residency budget would
    // evict it again; a resident section's replacement does not.
    int max_ring_chunks = std::numeric_limits<int>::max();
};

enum class SectionCompileFinishDisposition : std::uint8_t {
    satisfied,
    resolved_no_surface,
    blocked,
    retry,
};

enum class SectionCompileFinishResult : std::uint8_t {
    satisfied,
    resolved_no_surface,
    blocked,
    requeued,
    stale,
    retry_wait,
};

struct SectionCompilePublicationToken {
    std::string_view identity_key;
    std::uint64_t world_generation = 0;
    std::uint64_t resource_generation = 0;
    std::uint64_t section_generation = 0;
    std::uint64_t sequence_id = 0;
    std::uint64_t journal_revision = 0;
    bool resolved_no_surface = false;
};

struct SectionCompileJournalSnapshot {
    std::uint64_t desired_count = 0;
    std::uint64_t debt_count = 0;
    std::uint64_t in_flight_count = 0;
    std::uint64_t retry_wait_count = 0;
    std::uint64_t satisfied_count = 0;
    std::uint64_t resolved_no_surface_count = 0;
    std::uint64_t blocked_count = 0;
    std::uint64_t claim_total_count = 0;
    std::uint64_t satisfied_total_count = 0;
    std::uint64_t stale_finish_count = 0;
    std::uint64_t metadata_bytes = 0;
    std::uint64_t entry_capacity = 0;
    std::uint64_t metadata_byte_capacity = 0;
    std::uint64_t capacity_reject_count = 0;
    std::vector<SectionCompileDesired> entries;
};

// Metadata-only owner of native section compilation debt. Section content
// lives in the terrain store (scene/terrain_store.h); expanded section vectors
// and Vulkan objects never live here.
class SectionCompileJournal {
public:
    // A view at render distance 32 in each dimension the scene holds across trips
    // (k_dimensions_held).
    static constexpr std::size_t kDefaultEntryCapacity = 3 * 131584;
    static constexpr std::uint64_t kDefaultMetadataByteCapacity =
        3ull * 64ull * 1024ull * 1024ull;

    explicit SectionCompileJournal(
        std::size_t entry_capacity = kDefaultEntryCapacity,
        std::uint64_t metadata_byte_capacity = kDefaultMetadataByteCapacity);

    SectionCompileUpdateResult desire(SectionCompileDesired desired);
    // Claims the debt of `ready_resource_generation` nearest the camera:
    // the horizontally nearest column within its horizon first, then the
    // section nearest the camera's height in it. Without a camera, or
    // without debt in its dimension and no horizon, the oldest debt; under
    // a horizon, beyond it only the replacements of resident sections.
    std::optional<SectionCompileClaim> try_claim(
        std::uint64_t ready_resource_generation,
        const std::optional<SectionCompileCamera>& camera = std::nullopt);
    // A stale claim (superseded, removed or reset since it was taken)
    // finishes nothing.
    SectionCompileFinishResult finish(
        const SectionCompileClaim& claim,
        SectionCompileFinishDisposition disposition);

    bool tombstone(std::string_view identity_key, std::uint64_t sequence_id);
    // Makes the identity's revision debt again; true when that is new debt to
    // claim. `left_scene`: its section is not resident (evicted, or never
    // admitted), so a residency horizon holds the debt back again.
    // `until_retry_progress`: the revision waits in retry_wait for the next
    // advance_retry_epoch() instead of becoming debt now.
    // `expected_sequence`: only while still the desired sequence; a newer
    // one on its way is left alone.
    bool rearm(
        std::string_view identity_key,
        bool left_scene = false,
        bool until_retry_progress = false,
        std::optional<std::uint64_t> expected_sequence = std::nullopt);
    std::size_t rearm_all(const std::function<void()>& invalidate_work = {});
    std::size_t rearm_resource_generation(
        std::uint64_t world_generation,
        std::uint64_t resource_generation);
    void advance_retry_epoch();
    bool can_accept_identity(
        std::string_view identity_key,
        std::string_view dimension,
        std::string_view section_key) const;

    bool sequence_current(
        std::string_view identity_key,
        std::uint64_t sequence_id) const;
    std::uint64_t latest_sequence_for_identity(
        std::string_view identity_key) const;
    bool claim_current(const SectionCompileClaim& claim) const;
    bool compiled_ready_current(
        std::string_view identity_key,
        std::uint64_t world_generation,
        std::uint64_t resource_generation,
        std::uint64_t section_generation,
        std::uint64_t sequence_id,
        std::uint64_t journal_revision, bool resolved_no_surface = false) const;
    // Callback may mutate CPU scene ownership and report committed residency
    // through the supplied updater. No journal/lane reentry,
    // Vulkan calls, destruction, waits, or logging while the lock is held.
    void with_compiled_ready_publication_mask(
        std::span<const SectionCompilePublicationToken> tokens,
        const std::function<void(std::span<const std::uint8_t>,
            const std::function<void(const std::string&, bool)>&)>& commit);
    SectionCompileJournalSnapshot summary_snapshot() const;
    SectionCompileJournalSnapshot snapshot() const;
    // For each identity: 1 when its revision of these world and resource
    // generations resolved without a surface or were terminally omitted.
    std::vector<std::uint8_t> resolved_without_surface_mask(
        std::span<const std::string> identities,
        std::uint64_t world_generation,
        std::uint64_t resource_generation) const;
    void clear();

private:
    enum class State : std::uint8_t {
        debt,
        in_flight,
        retry_wait,
        satisfied,
        resolved_no_surface,
        blocked,
    };

    struct AgeKey {
        std::uint64_t resource_generation = 0;
        std::uint64_t ticket = 0;
        std::string identity;

        bool operator<(const AgeKey& other) const {
            if (resource_generation != other.resource_generation) {
                return resource_generation < other.resource_generation;
            }
            return ticket != other.ticket ? ticket < other.ticket : identity < other.identity;
        }
    };

    struct Entry {
        SectionCompileDesired desired;
        State state = State::debt;
        // A live proxy of this identity is in the store: its replacement
        // is claimable beyond a horizon.
        bool resident = false;
        std::uint64_t revision = 0;
        std::uint64_t debt_ticket = 0;
        std::uint64_t claim_id = 0;
        std::uint64_t claimed_retry_epoch = 0;
        // Debt only: its place in its column's entries.
        std::size_t debt_slot = 0;
    };

    // Debt of one resource generation in one chunk column.
    struct DebtColumnKey {
        std::uint64_t resource_generation = 0;
        std::uint64_t dimension_hash = 0;
        int x = 0;
        int z = 0;

        bool operator==(const DebtColumnKey&) const = default;
    };
    struct DebtColumnKeyHash {
        std::size_t operator()(const DebtColumnKey& key) const noexcept;
    };
    struct DebtColumn {
        DebtColumnKey key;
        std::vector<Entry*> entries;
        // Its entries whose identity is resident.
        std::size_t resident_entries = 0;
        // Its entries that are not underground.
        std::size_t surface_entries = 0;
    };

    static bool exact_compile_tuple(
        const SectionCompileDesired& left,
        const SectionCompileDesired& right);
    bool compiled_ready_current_locked(const SectionCompilePublicationToken& token) const;
    bool claim_current_locked(const SectionCompileClaim& claim) const;
    static std::uint64_t metadata_bytes(
        const SectionCompileDesired& desired) noexcept;
    void remove_debt_indexes_locked(Entry& entry);
    void add_debt_indexes_locked(Entry& entry);
    Entry* nearest_debt_locked(
        std::uint64_t resource_generation,
        const SectionCompileCamera& camera) const;
    SectionCompileFinishResult retry_claim_locked(Entry& entry, const SectionCompileClaim& claim);
    void fill_summary_locked(SectionCompileJournalSnapshot& result) const;

    const std::size_t entry_capacity_;
    const std::uint64_t metadata_byte_capacity_;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Entry> entries_;
    std::unordered_map<std::string, std::uint64_t> tombstone_sequence_by_key_;
    std::set<AgeKey> debt_by_age_;
    // Debt by column, in no order: a claim scans the columns for the one
    // nearest the camera, so a camera move re-ranks nothing. An emptied
    // column is swapped out.
    std::vector<DebtColumn> debt_columns_;
    std::unordered_map<DebtColumnKey, std::size_t, DebtColumnKeyHash> debt_column_index_;
    std::set<std::string> retry_wait_identities_;
    std::uint64_t next_revision_ = 0;
    std::uint64_t next_debt_ticket_ = 0;
    std::uint64_t next_claim_id_ = 0;
    std::uint64_t retry_epoch_ = 0;
    std::uint64_t claim_total_count_ = 0;
    std::uint64_t satisfied_total_count_ = 0;
    std::uint64_t stale_finish_count_ = 0;
    std::uint64_t metadata_bytes_ = 0;
    std::uint64_t debt_count_ = 0;
    std::uint64_t in_flight_count_ = 0;
    std::uint64_t retry_wait_count_ = 0;
    std::uint64_t satisfied_count_ = 0;
    std::uint64_t resolved_no_surface_count_ = 0;
    std::uint64_t blocked_count_ = 0;
    std::uint64_t capacity_reject_count_ = 0;
};

}  // namespace renderer::scene_async
