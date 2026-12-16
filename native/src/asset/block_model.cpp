#include "block_model.h"
#include "model_resolution_wait_graph.h"

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "nlohmann/json.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace renderer::asset {

struct Merged {
    std::map<std::string, BlockModelTexture> textures;
    std::vector<BlockModelElement> elements;
    bool has_elements = false;
};

struct BlockModelResolutionCache {
    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    std::map<std::string, std::shared_ptr<const Merged>> merged_by_model_id;
    ModelResolutionWaitGraph loading_models;
    BlockModelResolutionCacheStats stats;
};

namespace {

using nlohmann::json;

// A claim covers all allocation/copy/parse paths, including publication failure.
// Cache waiters must always be released before source workers can be joined.
struct ModelCacheLoadOwner {
    BlockModelResolutionCache& cache;
    const std::string& model;
    ModelCacheLoadOwner(BlockModelResolutionCache& value, const std::string& id)
        : cache(value), model(id) {}
    ModelCacheLoadOwner(const ModelCacheLoadOwner&) = delete;
    ModelCacheLoadOwner& operator=(const ModelCacheLoadOwner&) = delete;
    ~ModelCacheLoadOwner() {
        std::lock_guard lock(cache.mutex);
        cache.loading_models.release(model);
        cache.changed.notify_all();
    }
};


std::optional<CubeFace> face_from_name(const std::string& name) {
    if (name == "down") return CubeFace::Down;
    if (name == "up") return CubeFace::Up;
    if (name == "north") return CubeFace::North;
    if (name == "south") return CubeFace::South;
    if (name == "west") return CubeFace::West;
    if (name == "east") return CubeFace::East;
    return std::nullopt;
}

std::array<float, 3> read_vec3(const json& value, const std::array<float, 3>& fallback) {
    if (!value.is_array() || value.size() != 3) {
        return fallback;
    }
    return {value[0].get<float>(), value[1].get<float>(), value[2].get<float>()};
}

void parse_elements(const json& array, std::vector<BlockModelElement>& out) {
    for (const auto& element : array) {
        BlockModelElement parsed;
        parsed.from = read_vec3(element.value("from", json::array()), {0.0f, 0.0f, 0.0f});
        parsed.to = read_vec3(element.value("to", json::array()), {16.0f, 16.0f, 16.0f});
        if (element.contains("rotation") && element["rotation"].is_object()) {
            const json& rotation = element["rotation"];
            ElementRotation parsed_rotation;
            parsed_rotation.origin =
                read_vec3(rotation.value("origin", json::array()), {8.0f, 8.0f, 8.0f});
            const std::string axis = rotation.value("axis", std::string("y"));
            char axis_char = axis.empty() ? 'y' : axis.front();
            if (axis_char >= 'A' && axis_char <= 'Z') {
                axis_char = static_cast<char>(axis_char - 'A' + 'a');
            }
            parsed_rotation.axis = axis_char;
            parsed_rotation.angle = rotation.value("angle", 0.0f);
            parsed_rotation.rescale = rotation.value("rescale", false);
            parsed.rotation = parsed_rotation;
        }
        if (element.contains("light_emission") && element["light_emission"].is_number_integer()) {
            parsed.light_emission =
                static_cast<std::uint8_t>(std::clamp(element["light_emission"].get<int>(), 0, 15));
        }
        if (element.contains("faces") && element["faces"].is_object()) {
            for (const auto& [name, value] : element["faces"].items()) {
                const std::optional<CubeFace> face = face_from_name(name);
                if (!face.has_value()) {
                    continue;
                }
                BlockModelFace parsed_face;
                parsed_face.texture_ref = value.value("texture", std::string());
                if (value.contains("uv") && value["uv"].is_array() && value["uv"].size() == 4) {
                    const json& uv = value["uv"];
                    parsed_face.uv = {uv[0].get<float>(), uv[1].get<float>(),
                                      uv[2].get<float>(), uv[3].get<float>()};
                    parsed_face.uv_explicit = true;
                }
                parsed_face.tintindex = value.value("tintindex", -1);
                parsed_face.rotation = value.value("rotation", 0);
                if (value.contains("cullface") && value["cullface"].is_string()) {
                    parsed_face.cullface = face_from_name(value["cullface"].get<std::string>());
                }
                parsed.faces.emplace(*face, std::move(parsed_face));
            }
        }
        out.push_back(std::move(parsed));
    }
}

// Minecraft 26.2 TextureSlots/Material: references are strings; values may be
// strings or structured sprite materials. A child replaces the entire slot.
void merge_textures(const json& document, Merged& merged) {
    if (!document.contains("textures")) return;
    if (!document["textures"].is_object())
        throw std::runtime_error("block model textures must be an object");
    for (const auto& [name, value] : document["textures"].items()) {
        BlockModelTexture texture;
        if (value.is_string()) {
            texture.sprite_or_reference = value.get<std::string>();
        } else if (value.is_object() && value.contains("sprite") && value["sprite"].is_string()) {
            texture.sprite_or_reference = value["sprite"].get<std::string>();
            if (value.contains("force_translucent") && !value["force_translucent"].is_boolean())
                throw std::runtime_error("block model force_translucent must be boolean: " + name);
            texture.force_translucent = value.value("force_translucent", false);
            if (!texture.sprite_or_reference.empty() && texture.sprite_or_reference.front() == '#')
                throw std::runtime_error("block model structured sprite cannot be a reference: " + name);
        } else {
            throw std::runtime_error("block model texture material is malformed: " + name);
        }
        if (texture.sprite_or_reference.empty())
            throw std::runtime_error("block model texture material is empty: " + name);
        merged.textures[name] = std::move(texture);
    }
}

Merged merge_model(const std::string& model_id, const ModelSource& source,
                   std::set<std::string>& visiting) {
    if (visiting.count(model_id) != 0) {
        throw std::runtime_error("block model parent cycle at: " + model_id);
    }
    visiting.insert(model_id);

    const std::optional<std::string> text = source(model_id);
    if (!text.has_value()) {
        throw std::runtime_error("block model not found: " + model_id);
    }

    json document;
    try {
        document = json::parse(*text);
    } catch (const std::exception& ex) {
        throw std::runtime_error("block model JSON parse failed (" + model_id + "): " + ex.what());
    }

    Merged result;
    if (document.contains("parent") && document["parent"].is_string()) {
        result = merge_model(document["parent"].get<std::string>(), source, visiting);
    }
    merge_textures(document, result);
    if (document.contains("elements") && document["elements"].is_array()) {
        std::vector<BlockModelElement> elements;
        parse_elements(document["elements"], elements);
        result.elements = std::move(elements);  // child elements replace inherited ones
        result.has_elements = true;
    }

    visiting.erase(model_id);
    return result;
}

Merged merge_model_cached(
    const std::string& model_id,
    const ModelSource& source,
    std::set<std::string>& visiting,
    const std::shared_ptr<BlockModelResolutionCache>& cache) {

    if (!cache) {
        return merge_model(model_id, source, visiting);
    }
    if (visiting.count(model_id) != 0) {
        throw std::runtime_error("block model parent cycle at: " + model_id);
    }

    {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->merged_by_model_id.find(model_id);
            if (cached != cache->merged_by_model_id.end() && cached->second) {
                ++cache->stats.merged_hit_count;
                return *cached->second;
            }
            if (cache->loading_models.claim(model_id)) {
                ++cache->stats.merged_uncached_lookup_count;
                break;
            }
            ModelResolutionWaitGraph::Wait wait(cache->loading_models,model_id);
            cache->changed.wait(lock);
        }
    }

    ModelCacheLoadOwner owner(*cache,model_id);
    visiting.insert(model_id);
    Merged merged;
    try {
        const std::optional<std::string> text = source(model_id);
        if (!text.has_value()) {
            throw std::runtime_error("block model not found: " + model_id);
        }

        json document;
        try {
            document = json::parse(*text);
        } catch (const std::exception& ex) {
            throw std::runtime_error("block model JSON parse failed (" + model_id + "): " + ex.what());
        }

        if (document.contains("parent") && document["parent"].is_string()) {
            merged = merge_model_cached(
                document["parent"].get<std::string>(),
                source,
                visiting,
                cache);
        }
        merge_textures(document, merged);
        if (document.contains("elements") && document["elements"].is_array()) {
            std::vector<BlockModelElement> elements;
            parse_elements(document["elements"], elements);
            merged.elements = std::move(elements);
            merged.has_elements = true;
        }
        visiting.erase(model_id);
    } catch (...) {
        visiting.erase(model_id);
        throw;
    }

    auto shared = std::make_shared<const Merged>(std::move(merged));
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        cache->merged_by_model_id[model_id] = shared;
        ++cache->stats.merged_store_count;
    }
    return *shared;
}

BlockModelTexture resolve_texture_ref(std::string ref, const std::map<std::string, BlockModelTexture>& textures) {
    std::set<std::string> seen;
    while (!ref.empty() && ref.front() == '#') {
        const std::string name = ref.substr(1);
        if (seen.count(name) != 0) {
            return {};  // reference cycle -> unresolved
        }
        seen.insert(name);
        const auto it = textures.find(name);
        if (it == textures.end()) {
            return {};  // dangling reference -> unresolved
        }
        if (!it->second.sprite_or_reference.starts_with("#")) return it->second;
        ref = it->second.sprite_or_reference;
    }
    return {std::move(ref), false};
}

}  // namespace

std::shared_ptr<BlockModelResolutionCache> make_block_model_resolution_cache() {
    return std::make_shared<BlockModelResolutionCache>();
}

BlockModelResolutionCacheStats block_model_resolution_cache_stats(
    const std::shared_ptr<BlockModelResolutionCache>& cache) {
    if (!cache) {
        return {};
    }
    std::lock_guard<std::mutex> lock(cache->mutex);
    return cache->stats;
}

namespace {

ResolvedBlockModel finish_resolved_model(Merged merged) {
    ResolvedBlockModel resolved;
    resolved.textures = merged.textures;
    resolved.elements = std::move(merged.elements);
    for (BlockModelElement& element : resolved.elements) {
        for (auto& [face, model_face] : element.faces) {
            const auto material = resolve_texture_ref(model_face.texture_ref, resolved.textures);
            model_face.texture = material.sprite_or_reference;
            model_face.force_translucent = material.force_translucent;
        }
    }
    return resolved;
}

}  // namespace

ResolvedBlockModel resolve_block_model(const std::string& model_id, const ModelSource& source) {
    std::set<std::string> visiting;
    Merged merged = merge_model(model_id, source, visiting);
    return finish_resolved_model(std::move(merged));
}

ResolvedBlockModel resolve_block_model_cached(
    const std::string& model_id,
    const ModelSource& source,
    const std::shared_ptr<BlockModelResolutionCache>& cache) {
    std::set<std::string> visiting;
    Merged merged = merge_model_cached(model_id, source, visiting, cache);
    return finish_resolved_model(std::move(merged));
}

}  // namespace renderer::asset
