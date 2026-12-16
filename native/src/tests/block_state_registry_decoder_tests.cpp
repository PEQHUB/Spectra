#include "seam/block_state_registry_decoder.h"

#include "r2/r2_packet.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace renderer::seam;

namespace {

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        ++g_failures;
    }
}

struct EntrySpec {
    std::string block_name;
    std::string variant_key;
    std::uint32_t flags = 0;
    std::uint32_t fluid_facts = 0;
};

struct BuildConfig {
    std::uint32_t base_state_id = 0;
    std::uint64_t generation = 7;
    std::vector<EntrySpec> entries;
    // Negative-test overrides (0 / false = use the valid value).
    std::uint32_t force_entry_count = 0;
    std::uint32_t force_stride = 0;
    std::uint32_t force_state_count = 0;
    bool corrupt_first_name_length = false;
};

std::vector<std::uint8_t> build(const BuildConfig& cfg) {
    // Build a deduped UTF-8 string blob (the real exporter interns repeated names).
    std::vector<std::uint8_t> strings;
    std::map<std::string, std::uint32_t> interned;
    auto intern = [&](const std::string& s) -> std::pair<std::uint32_t, std::uint32_t> {
        const auto it = interned.find(s);
        if (it != interned.end()) {
            return {it->second, static_cast<std::uint32_t>(s.size())};
        }
        const std::uint32_t off = static_cast<std::uint32_t>(strings.size());
        strings.insert(strings.end(), s.begin(), s.end());
        interned[s] = off;
        return {off, static_cast<std::uint32_t>(s.size())};
    };

    std::vector<R2BlockStateEntry> entries;
    for (const EntrySpec& sp : cfg.entries) {
        const auto name = intern(sp.block_name);
        const auto vk = intern(sp.variant_key);
        R2BlockStateEntry e{};
        e.blockNameOffset = name.first;
        e.blockNameLength = name.second;
        e.variantKeyOffset = vk.first;
        e.variantKeyLength = vk.second;
        e.flags = sp.flags;
        e.fluidFacts = sp.fluid_facts;
        entries.push_back(e);
    }
    if (cfg.corrupt_first_name_length && !entries.empty()) {
        entries[0].blockNameLength = 0xFFFFFFu;  // past the end of the string blob
    }

    R2BlockStateRegistry meta{};
    meta.registryGeneration = cfg.generation;
    meta.baseStateId = cfg.base_state_id;
    meta.stateCount = cfg.force_state_count != 0 ? cfg.force_state_count
                                                 : static_cast<std::uint32_t>(cfg.entries.size());

    std::uint32_t off = sizeof(R2BlockStateRegistry);
    const std::uint32_t entry_count =
        cfg.force_entry_count != 0 ? cfg.force_entry_count : static_cast<std::uint32_t>(entries.size());
    const std::uint32_t stride =
        cfg.force_stride != 0 ? cfg.force_stride : static_cast<std::uint32_t>(sizeof(R2BlockStateEntry));
    meta.entryTable = R2BlobRef{off, entry_count, stride, 0u};
    off += static_cast<std::uint32_t>(entries.size() * sizeof(R2BlockStateEntry));
    meta.stringBlob = R2BlobRef{off, static_cast<std::uint32_t>(strings.size()), 1u, 0u};

    std::vector<std::uint8_t> buf(sizeof(meta), 0);
    std::memcpy(buf.data(), &meta, sizeof(meta));
    const std::uint8_t* entry_bytes = reinterpret_cast<const std::uint8_t*>(entries.data());
    buf.insert(buf.end(), entry_bytes, entry_bytes + entries.size() * sizeof(R2BlockStateEntry));
    buf.insert(buf.end(), strings.begin(), strings.end());
    return buf;
}

#include "block_state_fluid_decoder_tests.inl"
}  // namespace

int main() {
    test_invalid_fluid_facts();
    // Happy path: an oak_log's three axis states + stone + air, with a baseStateId
    // offset and a deduped block name shared across the three log states.
    {
        BuildConfig cfg;
        cfg.base_state_id = 100;
        cfg.entries = {
            {"minecraft:air", "", R2_BLOCKSTATE_FLAG_AIR},  // id 100
            {"minecraft:stone", "", 0},                     // id 101
            {"minecraft:oak_log", "axis=x", 0},             // id 102
            {"minecraft:oak_log", "axis=y", 0},             // id 103
            {"minecraft:oak_log", "axis=z", 0},             // id 104
        };
        const std::vector<std::uint8_t> buf = build(cfg);
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(buf.data(), buf.size());
        check(res.ok, "happy: decode ok");
        if (res.ok) {
            const DecodedBlockStateRegistry& reg = res.registry;
            check(reg.registry_generation == 7, "happy: generation carried");
            check(reg.base_state_id == 100, "happy: base id carried");
            check(reg.entries.size() == 5, "happy: entry count");

            const BlockStateEntry* air = reg.lookup(100);
            check(air != nullptr && air->block_name == "minecraft:air", "happy: id 100 -> air");
            check(air != nullptr && air->is_air(), "happy: air flag set");
            check(reg.is_air(100), "happy: is_air(100)");

            const BlockStateEntry* stone = reg.lookup(101);
            check(stone != nullptr && stone->block_name == "minecraft:stone", "happy: id 101 -> stone");
            check(stone != nullptr && stone->variant_key.empty(), "happy: stone default variant");
            check(stone != nullptr && !stone->is_air(), "happy: stone not air");

            const BlockStateEntry* log_y = reg.lookup(103);
            check(log_y != nullptr && log_y->block_name == "minecraft:oak_log", "happy: id 103 -> oak_log");
            check(log_y != nullptr && log_y->variant_key == "axis=y", "happy: id 103 variant axis=y");

            const BlockStateEntry* log_z = reg.lookup(104);
            check(log_z != nullptr && log_z->variant_key == "axis=z", "happy: id 104 variant axis=z");

            // Below-base and past-end lookups return nullptr (no UB, no clamp).
            check(reg.lookup(99) == nullptr, "happy: id below base -> nullptr");
            check(reg.lookup(105) == nullptr, "happy: id past end -> nullptr");
            check(!reg.is_air(105), "happy: is_air out of range -> false");
        }
    }

    // The registry is asset-source-free: pack sources arrive in R2_PKT_SOURCE_MANIFEST.
    {
        BuildConfig cfg;
        cfg.entries = {{"minecraft:stone", "", 0}};
        const std::vector<std::uint8_t> buf = build(cfg);
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(buf.data(), buf.size());
        check(res.ok, "asset-source-free registry decodes");
    }

    // Truncated payload (smaller than the metadata struct) is rejected.
    {
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(nullptr, 0);
        check(!res.ok && res.reason == R2_REJECT_BAD_PACKET_SIZE, "null payload rejected");

        BuildConfig cfg;
        cfg.entries = {{"minecraft:stone", "", 0}};
        const std::vector<std::uint8_t> buf = build(cfg);
        const BlockStateRegistryDecodeResult res2 = decode_block_state_registry(buf.data(), 10);
        check(!res2.ok && res2.reason == R2_REJECT_BAD_PACKET_SIZE, "tiny payload rejected");
    }

    // entryTable.count disagreeing with stateCount is a schema mismatch.
    {
        BuildConfig cfg;
        cfg.entries = {{"minecraft:stone", "", 0}, {"minecraft:dirt", "", 0}};
        cfg.force_entry_count = 5;  // table claims 5, stateCount says 2
        const std::vector<std::uint8_t> buf = build(cfg);
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_SCHEMA_MISMATCH, "entry count mismatch rejected");
    }

    // entryTable.stride disagreeing with sizeof(entry) is a schema mismatch.
    {
        BuildConfig cfg;
        cfg.entries = {{"minecraft:stone", "", 0}};
        cfg.force_stride = 16;
        const std::vector<std::uint8_t> buf = build(cfg);
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_SCHEMA_MISMATCH, "stride mismatch rejected");
    }

    // stateCount of zero is rejected (there is always at least air). build() keys
    // off entries.size(), so zero it out in the serialized metadata directly.
    {
        BuildConfig cfg;
        cfg.entries = {{"minecraft:stone", "", 0}};
        std::vector<std::uint8_t> buf = build(cfg);
        R2BlockStateRegistry meta{};
        std::memcpy(&meta, buf.data(), sizeof(meta));
        meta.stateCount = 0;
        meta.entryTable.count = 0;
        std::memcpy(buf.data(), &meta, sizeof(meta));
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_BAD_INDEX_BOUNDS, "zero stateCount rejected");
    }

    // A per-entry string slice that runs past the blob is rejected (fail-closed).
    {
        BuildConfig cfg;
        cfg.entries = {{"minecraft:stone", "", 0}};
        cfg.corrupt_first_name_length = true;
        const std::vector<std::uint8_t> buf = build(cfg);
        const BlockStateRegistryDecodeResult res = decode_block_state_registry(buf.data(), buf.size());
        check(!res.ok && res.reason == R2_REJECT_BAD_BLOB_BOUNDS, "out-of-blob string slice rejected");
    }

    {
        BuildConfig cfg;
        cfg.entries = {{"minecraft:barrier", "", R2_BLOCKSTATE_FLAG_INVISIBLE},
            {"minecraft:water", "level=0", R2_BLOCKSTATE_FLAG_INVISIBLE | R2_BLOCKSTATE_FLAG_FLUID,
                R2_FLUID_KIND_WATER | (8u << R2_FLUID_AMOUNT_SHIFT) | R2_FLUID_SOURCE | R2_FLUID_REPLACE_MODEL},
            {"minecraft:chest", "", R2_BLOCKSTATE_FLAG_INVISIBLE | R2_BLOCKSTATE_FLAG_BLOCK_ENTITY}};
        auto bytes = build(cfg);
        auto decoded = decode_block_state_registry(bytes.data(), bytes.size());
        check(decoded.ok && decoded.registry.entries[0].invisible() && !decoded.registry.entries[0].is_air()
            && decoded.registry.entries[1].has_fluid() && decoded.registry.entries[2].has_block_entity(),
            "render intent is exported independently from air/content classification");
        cfg.entries[0].flags = 1u << 31;
        bytes = build(cfg);
        check(!decode_block_state_registry(bytes.data(), bytes.size()).ok, "unknown render flags rejected");
        cfg.entries[0].flags = 0; cfg.entries[0].block_name.clear();
        bytes = build(cfg);
        check(!decode_block_state_registry(bytes.data(), bytes.size()).ok, "missing block identity rejected");
    }
    if (g_failures == 0) {
        std::printf("native_block_state_registry_decoder_tests: all passed\n");
        return 0;
    }
    std::printf("native_block_state_registry_decoder_tests: %d failure(s)\n", g_failures);
    return 1;
}
