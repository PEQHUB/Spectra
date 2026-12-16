#ifndef NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_QUEUE_INDEX_H
#define NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_QUEUE_INDEX_H

#include <algorithm>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace renderer::scene_async {

template <typename Queue>
void rebuild_scene_residency_queue_index(
    const Queue& queue,
    std::unordered_map<std::string, std::vector<std::size_t>>& index_by_key) {
    index_by_key.clear();
    index_by_key.reserve(queue.size());
    for (std::size_t i = 0; i < queue.size(); ++i) {
        index_by_key[queue[i].identity_key].push_back(i);
    }
}

template <typename Queue>
std::vector<typename Queue::value_type> remove_scene_residency_queue_indices(
    Queue& queue,
    std::unordered_map<std::string, std::vector<std::size_t>>& index_by_key,
    std::vector<std::size_t> indices) {
    if (indices.empty()) {
        return {};
    }

    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());

    std::vector<typename Queue::value_type> removed;
    removed.reserve(indices.size());
    for (std::size_t index : indices) {
        if (index < queue.size()) {
            removed.push_back(std::move(queue[index]));
        }
    }
    for (auto it = indices.rbegin(); it != indices.rend(); ++it) {
        if (*it < queue.size()) {
            queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(*it));
        }
    }
    rebuild_scene_residency_queue_index(queue, index_by_key);
    return removed;
}

template <typename Queue>
std::vector<typename Queue::value_type> remove_scene_residency_queue_identity(
    Queue& queue,
    std::unordered_map<std::string, std::vector<std::size_t>>& index_by_key,
    const std::string& identity_key) {
    const auto found = index_by_key.find(identity_key);
    if (found == index_by_key.end()) {
        return {};
    }
    return remove_scene_residency_queue_indices(queue, index_by_key, found->second);
}

template <typename Queue>
std::vector<typename Queue::value_type> remove_scene_residency_queue_identities(
    Queue& queue,
    std::unordered_map<std::string, std::vector<std::size_t>>& index_by_key,
    const std::unordered_set<std::string>& identity_keys) {
    if (identity_keys.empty()) {
        return {};
    }

    std::vector<std::size_t> indices;
    for (const std::string& identity_key : identity_keys) {
        const auto found = index_by_key.find(identity_key);
        if (found != index_by_key.end()) {
            indices.insert(indices.end(), found->second.begin(), found->second.end());
        }
    }
    return remove_scene_residency_queue_indices(queue, index_by_key, std::move(indices));
}

}  // namespace renderer::scene_async

#endif  // NATIVE_RENDERER_SCENE_ASYNC_SCENE_RESIDENCY_QUEUE_INDEX_H
