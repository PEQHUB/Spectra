#pragma once

#include <map>
#include <cstdint>
#include <string>
#include <vector>

// Reads a Minecraft blockstates/<block>.json definition and selects the model(s)
// for one block state. This is the half of native's block-state resolution that
// lives in the resource pack (the other half, id -> block name + variant key, is
// the R2BlockStateRegistry seam). Together they replace Minecraft's own model
// resolution so native owns the full asset pipeline.

namespace renderer::asset {

// One model the state applies, with the blockstates-level whole-model rotation.
// (Distinct from per-face UV rotation and from element rotation inside the model.)
struct ModelApplication {
    std::string model;   // resource id as written, e.g. "minecraft:block/oak_log"
    int x = 0;           // rotation about X in degrees (0/90/180/270)
    int y = 0;           // rotation about Y in degrees (0/90/180/270)
    bool uvlock = false;
    std::uint32_t weight = 1;        // weighted-array entry weight; defaults to 1
    std::uint32_t choice_group = 0;  // nonzero alternatives come from one weighted array
    std::uint32_t choice_count = 1;  // alternatives in that weighted array
    int z = 0;           // appended to preserve existing aggregate initializer fields
};

struct BlockStateDefinitionCacheStats {
    std::uint64_t parse_hit_count = 0;
    std::uint64_t parse_uncached_lookup_count = 0;
    std::uint64_t parse_store_count = 0;
    std::uint64_t parse_evict_count = 0;
    std::uint64_t selection_hit_count = 0;
    std::uint64_t selection_uncached_lookup_count = 0;
    std::uint64_t selection_store_count = 0;
    std::uint64_t selection_evict_count = 0;
    std::uint64_t cached_definition_count = 0;
    std::uint64_t cached_selection_count = 0;
};

BlockStateDefinitionCacheStats block_state_definition_cache_stats();
void clear_block_state_definition_cache();

// Parse a canonical "name=value,name=value" variant key into a property map.
// "" -> empty map. Values never contain '=' or ',' in Minecraft property syntax.
std::map<std::string, std::string> parse_variant_key(const std::string& variant_key);

// Select the model applications for a state given its full property map.
// Supports `variants` (subset match; most-specific key wins; weighted arrays are
// preserved as same-group alternatives) and `multipart` (when = prop-map AND, with
// '|' value alternatives / nested OR / AND; missing when = always applies). Returns
// empty when nothing matches (caller renders nothing). Throws std::runtime_error on
// malformed JSON / structure.
std::vector<ModelApplication> select_model_applications(
    const std::string& blockstates_json,
    const std::map<std::string, std::string>& properties);

}  // namespace renderer::asset
