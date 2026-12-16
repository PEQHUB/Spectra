#include "block_state_definition.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "nlohmann/json.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace renderer::asset {
namespace {

using nlohmann::json;

constexpr std::size_t kMaxCachedBlockStateDefinitions = 256;
constexpr std::size_t kMaxCachedSelectionsPerDefinition = 256;

enum class DefinitionKind {
    Empty,
    Variants,
    Multipart,
};

enum class WhenKind {
    All,
    Any,
    Match,
};

struct WhenCondition {
    WhenKind kind = WhenKind::Match;
    std::vector<WhenCondition> children;
    std::map<std::string, std::string> property_specs;
};

struct VariantDefinition {
    std::map<std::string, std::string> constraints;
    std::vector<ModelApplication> applications;
    std::size_t specificity = 0;
};

struct MultipartDefinition {
    bool has_condition = false;
    WhenCondition condition;
    std::vector<ModelApplication> applications;
};

struct CachedSelectionEntry {
    std::string properties_key;
    std::shared_ptr<const std::vector<ModelApplication>> applications;
};

struct SelectionCache {
    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    std::list<CachedSelectionEntry> lru;
    std::unordered_map<std::string, std::list<CachedSelectionEntry>::iterator> by_properties;
    std::set<std::string> loading_properties;
};

struct CompiledBlockStateDefinition {
    DefinitionKind kind = DefinitionKind::Empty;
    std::vector<VariantDefinition> variants;
    std::vector<MultipartDefinition> multipart;
    std::shared_ptr<SelectionCache> selections = std::make_shared<SelectionCache>();
};

struct CachedDefinitionEntry {
    std::string blockstates_json;
    std::shared_ptr<const CompiledBlockStateDefinition> definition;
};

struct DefinitionCache {
    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    std::list<CachedDefinitionEntry> lru;
    std::unordered_map<std::string, std::list<CachedDefinitionEntry>::iterator> by_json;
    std::set<std::string> loading_json;
    BlockStateDefinitionCacheStats stats;
    std::atomic<std::uint64_t> selection_hit_count{0};
    std::atomic<std::uint64_t> selection_uncached_lookup_count{0};
    std::atomic<std::uint64_t> selection_store_count{0};
    std::atomic<std::uint64_t> selection_evict_count{0};
};

DefinitionCache& definition_cache() {
    static DefinitionCache cache;
    return cache;
}

// A blockstates `when`/property value may be a string ("north"), bool (true), or
// number (3). Normalize to the string form properties are compared in.
std::string value_to_string(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    if (v.is_number_unsigned()) return std::to_string(v.get<unsigned long long>());
    if (v.is_number_float()) return std::to_string(v.get<double>());
    return v.dump();
}

// Does `actual` match the spec, where spec may list '|'-separated alternatives?
bool value_in_spec(const std::string& spec, const std::string& actual) {
    std::size_t start = 0;
    while (true) {
        const std::size_t bar = spec.find('|', start);
        const std::string opt =
            spec.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
        if (opt == actual) return true;
        if (bar == std::string::npos) return false;
        start = bar + 1;
    }
}

bool spec_matches_props(const std::map<std::string, std::string>& specs,
                        const std::map<std::string, std::string>& props) {
    for (const auto& [key, spec] : specs) {
        const auto pit = props.find(key);
        if (pit == props.end() || !value_in_spec(spec, pit->second)) {
            return false;
        }
    }
    return true;
}

#include "block_state_definition_parse_applications.inl"

WhenCondition compile_when(const json& when) {
    if (!when.is_object()) {
        throw std::runtime_error("multipart when entry must be an object");
    }
    if (when.contains("OR")) {
        WhenCondition compiled;
        compiled.kind = WhenKind::Any;
        for (const auto& sub : when.at("OR")) {
            compiled.children.push_back(compile_when(sub));
        }
        return compiled;
    }
    if (when.contains("AND")) {
        WhenCondition compiled;
        compiled.kind = WhenKind::All;
        for (const auto& sub : when.at("AND")) {
            compiled.children.push_back(compile_when(sub));
        }
        return compiled;
    }
    WhenCondition compiled;
    compiled.kind = WhenKind::Match;
    for (auto it = when.begin(); it != when.end(); ++it) {
        compiled.property_specs[it.key()] = value_to_string(it.value());
    }
    return compiled;
}

bool when_matches(const WhenCondition& when, const std::map<std::string, std::string>& props) {
    switch (when.kind) {
    case WhenKind::Any:
        for (const WhenCondition& sub : when.children) {
            if (when_matches(sub, props)) {
                return true;
            }
        }
        return false;
    case WhenKind::All:
        for (const WhenCondition& sub : when.children) {
            if (!when_matches(sub, props)) {
                return false;
            }
        }
        return true;
    case WhenKind::Match:
        return spec_matches_props(when.property_specs, props);
    }
    return true;
}

std::string canonical_properties_key(const std::map<std::string, std::string>& properties) {
    std::string key;
    for (const auto& [name, value] : properties) {
        key += std::to_string(name.size());
        key.push_back(':');
        key += name;
        key.push_back('=');
        key += std::to_string(value.size());
        key.push_back(':');
        key += value;
        key.push_back(';');
    }
    return key;
}

CompiledBlockStateDefinition compile_definition(const std::string& blockstates_json) {
    const json root = json::parse(blockstates_json);
    CompiledBlockStateDefinition compiled;
    std::uint32_t next_choice_group = 1u;

    if (root.contains("variants") && root.at("variants").is_object()) {
        compiled.kind = DefinitionKind::Variants;
        const json& variants = root.at("variants");
        for (auto it = variants.begin(); it != variants.end(); ++it) {
            VariantDefinition variant;
            variant.constraints = parse_variant_key(it.key());
            variant.specificity = variant.constraints.size();
            variant.applications = parse_apply(it.value(), next_choice_group++);
            compiled.variants.push_back(std::move(variant));
        }
        std::stable_sort(
            compiled.variants.begin(),
            compiled.variants.end(),
            [](const VariantDefinition& a, const VariantDefinition& b) {
                return a.specificity > b.specificity;
            });
        return compiled;
    }

    if (root.contains("multipart") && root.at("multipart").is_array()) {
        compiled.kind = DefinitionKind::Multipart;
        for (const auto& part : root.at("multipart")) {
            MultipartDefinition multipart;
            if (part.contains("when")) {
                multipart.has_condition = true;
                multipart.condition = compile_when(part.at("when"));
            }
            if (!part.contains("apply")) {
                throw std::runtime_error("multipart entry missing \"apply\"");
            }
            multipart.applications = parse_apply(part.at("apply"), next_choice_group++);
            compiled.multipart.push_back(std::move(multipart));
        }
        return compiled;
    }

    return compiled;
}

std::shared_ptr<const CompiledBlockStateDefinition> cached_compile_definition(
    const std::string& blockstates_json) {

    DefinitionCache& cache = definition_cache();
    {
        std::unique_lock<std::mutex> lock(cache.mutex);
        for (;;) {
            const auto cached = cache.by_json.find(blockstates_json);
            if (cached != cache.by_json.end()) {
                cache.lru.splice(cache.lru.begin(), cache.lru, cached->second);
                ++cache.stats.parse_hit_count;
                return cached->second->definition;
            }
            const auto [loading_it, inserted] = cache.loading_json.insert(blockstates_json);
            if (inserted) {
                (void)loading_it;
                ++cache.stats.parse_uncached_lookup_count;
                break;
            }
            cache.changed.wait(lock);
        }
    }

    std::shared_ptr<const CompiledBlockStateDefinition> compiled;
    try {
        compiled = std::make_shared<const CompiledBlockStateDefinition>(
            compile_definition(blockstates_json));
    } catch (...) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.loading_json.erase(blockstates_json);
        cache.changed.notify_all();
        throw;
    }

    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.lru.push_front(CachedDefinitionEntry{blockstates_json, compiled});
        cache.by_json.emplace(cache.lru.front().blockstates_json, cache.lru.begin());
        ++cache.stats.parse_store_count;
        while (cache.lru.size() > kMaxCachedBlockStateDefinitions) {
            cache.by_json.erase(cache.lru.back().blockstates_json);
            cache.lru.pop_back();
            ++cache.stats.parse_evict_count;
        }
        cache.loading_json.erase(blockstates_json);
        cache.changed.notify_all();
    }
    return compiled;
}

std::vector<ModelApplication> select_impl(const CompiledBlockStateDefinition& definition,
                                          const std::map<std::string, std::string>& properties) {
    std::vector<ModelApplication> out;

    if (definition.kind == DefinitionKind::Variants) {
        // Most-specific matching key wins (handles a "" default alongside specifics).
        for (const VariantDefinition& variant : definition.variants) {
            if (spec_matches_props(variant.constraints, properties)) {
                out.insert(out.end(), variant.applications.begin(), variant.applications.end());
                return out;
            }
        }
        return out;
    }

    if (definition.kind == DefinitionKind::Multipart) {
        for (const MultipartDefinition& part : definition.multipart) {
            if (part.has_condition && !when_matches(part.condition, properties)) {
                continue;
            }
            out.insert(out.end(), part.applications.begin(), part.applications.end());
        }
        return out;
    }

    return out;  // neither variants nor multipart: renders nothing
}

std::vector<ModelApplication> select_cached(
    const CompiledBlockStateDefinition& definition,
    const std::map<std::string, std::string>& properties) {

    const std::shared_ptr<SelectionCache> selection_cache = definition.selections;
    if (!selection_cache) {
        return select_impl(definition, properties);
    }

    DefinitionCache& cache = definition_cache();
    const std::string properties_key = canonical_properties_key(properties);
    {
        std::unique_lock<std::mutex> lock(selection_cache->mutex);
        for (;;) {
            const auto cached = selection_cache->by_properties.find(properties_key);
            if (cached != selection_cache->by_properties.end()) {
                selection_cache->lru.splice(
                    selection_cache->lru.begin(),
                    selection_cache->lru,
                    cached->second);
                cache.selection_hit_count.fetch_add(1, std::memory_order_relaxed);
                return *cached->second->applications;
            }
            const auto [loading_it, inserted] =
                selection_cache->loading_properties.insert(properties_key);
            if (inserted) {
                (void)loading_it;
                cache.selection_uncached_lookup_count.fetch_add(
                    1,
                    std::memory_order_relaxed);
                break;
            }
            selection_cache->changed.wait(lock);
        }
    }

    std::shared_ptr<const std::vector<ModelApplication>> selected;
    try {
        selected = std::make_shared<const std::vector<ModelApplication>>(
            select_impl(definition, properties));
    } catch (...) {
        std::lock_guard<std::mutex> lock(selection_cache->mutex);
        selection_cache->loading_properties.erase(properties_key);
        selection_cache->changed.notify_all();
        throw;
    }

    {
        std::lock_guard<std::mutex> lock(selection_cache->mutex);
        selection_cache->lru.push_front(CachedSelectionEntry{properties_key, selected});
        selection_cache->by_properties.emplace(
            selection_cache->lru.front().properties_key,
            selection_cache->lru.begin());
        cache.selection_store_count.fetch_add(1, std::memory_order_relaxed);
        while (selection_cache->lru.size() > kMaxCachedSelectionsPerDefinition) {
            selection_cache->by_properties.erase(selection_cache->lru.back().properties_key);
            selection_cache->lru.pop_back();
            cache.selection_evict_count.fetch_add(1, std::memory_order_relaxed);
        }
        selection_cache->loading_properties.erase(properties_key);
        selection_cache->changed.notify_all();
    }
    return *selected;
}

}  // namespace

BlockStateDefinitionCacheStats block_state_definition_cache_stats() {
    DefinitionCache& cache = definition_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    BlockStateDefinitionCacheStats stats = cache.stats;
    stats.selection_hit_count =
        cache.selection_hit_count.load(std::memory_order_relaxed);
    stats.selection_uncached_lookup_count =
        cache.selection_uncached_lookup_count.load(std::memory_order_relaxed);
    stats.selection_store_count =
        cache.selection_store_count.load(std::memory_order_relaxed);
    stats.selection_evict_count =
        cache.selection_evict_count.load(std::memory_order_relaxed);
    stats.cached_definition_count = cache.lru.size();
    stats.cached_selection_count = 0;
    for (const CachedDefinitionEntry& entry : cache.lru) {
        if (!entry.definition || !entry.definition->selections) {
            continue;
        }
        std::lock_guard<std::mutex> selection_lock(entry.definition->selections->mutex);
        stats.cached_selection_count += entry.definition->selections->lru.size();
    }
    return stats;
}

void clear_block_state_definition_cache() {
    DefinitionCache& cache = definition_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.lru.clear();
    cache.by_json.clear();
    cache.loading_json.clear();
    cache.stats = {};
    cache.selection_hit_count.store(0, std::memory_order_relaxed);
    cache.selection_uncached_lookup_count.store(0, std::memory_order_relaxed);
    cache.selection_store_count.store(0, std::memory_order_relaxed);
    cache.selection_evict_count.store(0, std::memory_order_relaxed);
    cache.changed.notify_all();
}

std::map<std::string, std::string> parse_variant_key(const std::string& variant_key) {
    std::map<std::string, std::string> props;
    if (variant_key.empty()) return props;
    std::size_t start = 0;
    while (start <= variant_key.size()) {
        const std::size_t comma = variant_key.find(',', start);
        const std::string pair =
            variant_key.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const std::size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            props[pair.substr(0, eq)] = pair.substr(eq + 1);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return props;
}

std::vector<ModelApplication> select_model_applications(
    const std::string& blockstates_json,
    const std::map<std::string, std::string>& properties) {
    try {
        return select_cached(*cached_compile_definition(blockstates_json), properties);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("blockstates parse/select failed: ") + e.what());
    }
}

}  // namespace renderer::asset
