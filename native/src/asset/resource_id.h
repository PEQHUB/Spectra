#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

// Resource ids as the native asset pipeline uses them: Minecraft's canonical
// "namespace:path" spelling, and texture ids interned to integer handles.

namespace renderer::asset {

// The canonical Minecraft resource-location spelling: a bare id gets the
// vanilla namespace; an empty or "#reference" id is unresolved (empty).
inline std::string canonical_resource_id(const std::string_view resource_id) {
    if (resource_id.empty() || resource_id.front() == '#') {
        return {};
    }
    if (resource_id.find(':') == std::string_view::npos) {
        return "minecraft:" + std::string(resource_id);
    }
    return std::string(resource_id);
}

// A texture id interned once for the life of the process: equal canonical ids
// share one dense handle, so meshing carries, compares and indexes integers,
// never texture strings. Handle 0 is the unresolved (empty) id.
using TextureHandle = std::uint32_t;
inline constexpr TextureHandle kNoTexture = 0;

namespace detail {

struct TextureIds {
    std::mutex mutex;
    std::unordered_map<std::string, TextureHandle> handles{{std::string{}, kNoTexture}};
    // Indexed by handle; deque elements never move, so ids stay valid.
    std::deque<std::string> ids{std::string{}};
};

inline TextureIds& texture_ids() {
    static TextureIds ids;
    return ids;
}

}  // namespace detail

inline TextureHandle intern_texture(const std::string_view resource_id) {
    std::string id = canonical_resource_id(resource_id);
    detail::TextureIds& ids = detail::texture_ids();
    const std::lock_guard<std::mutex> lock(ids.mutex);
    const auto [found, inserted] =
        ids.handles.try_emplace(std::move(id), static_cast<TextureHandle>(ids.ids.size()));
    if (inserted) {
        ids.ids.push_back(found->first);
    }
    return found->second;
}

// The canonical id of a handle; empty for kNoTexture and unknown handles.
inline const std::string& texture_id(const TextureHandle handle) {
    static const std::string unknown;
    detail::TextureIds& ids = detail::texture_ids();
    const std::lock_guard<std::mutex> lock(ids.mutex);
    return handle < ids.ids.size() ? ids.ids[handle] : unknown;
}

}  // namespace renderer::asset
