// Included inside renderer::asset after compiled lookup/cache definitions.
namespace {
template<typename CacheType>
struct ScopedResourceCacheLoadOwner {
    CacheType* cache;
    const std::string& relative;
    bool text;
    ScopedResourceCacheLoadOwner(CacheType* value, const std::string& id, bool is_text)
        : cache(value), relative(id), text(is_text) {}
    ScopedResourceCacheLoadOwner(const ScopedResourceCacheLoadOwner&) = delete;
    ScopedResourceCacheLoadOwner& operator=(const ScopedResourceCacheLoadOwner&) = delete;
    ~ScopedResourceCacheLoadOwner() {
        if (cache == nullptr) return;
        std::lock_guard lock(cache->mutex);
        (text ? cache->loading_text_relative : cache->loading_relative).erase(relative);
        cache->changed.notify_all();
    }
};
} // namespace

LocatedAsset ResourcePackStack::locate_cached(const std::string& relative) const {
    std::shared_ptr<Cache> cache = cache_;
    if (cache) {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->bytes_by_relative.find(relative);
            if (cached != cache->bytes_by_relative.end()) {
                ++cache->stats.byte_hit_count;
                return cached->second;
            }
            if (cache->missing_relative.find(relative) != cache->missing_relative.end()) {
                ++cache->stats.missing_hit_count;
                return {};
            }
            const auto [loading_it, loading_inserted] = cache->loading_relative.insert(relative);
            if (loading_inserted) {
                (void)loading_it;
                ++cache->stats.uncached_lookup_count;
                break;
            }
            cache->changed.wait(lock);
        }
    }

    ScopedResourceCacheLoadOwner load_owner(cache.get(),relative,false);
    LocatedAsset located = read_bytes_uncached(relative);
    if (cache) {
        std::lock_guard<std::mutex> lock(cache->mutex);
        if (located.bytes) {
            cache->bytes_by_relative[relative] = located;
            cache->missing_relative.erase(relative);
            ++cache->stats.byte_store_count;
        } else {
            cache->missing_relative.insert(relative);
            ++cache->stats.missing_store_count;
        }
    }
    return located;
}

std::shared_ptr<const std::vector<std::uint8_t>> ResourcePackStack::read_bytes_shared(
    const std::string& relative) const {
    return locate_cached(relative).bytes;
}

std::shared_ptr<const std::string> ResourcePackStack::read_text_shared(
    const std::string& relative) const {
    std::shared_ptr<Cache> cache = cache_;
    if (cache) {
        std::unique_lock<std::mutex> lock(cache->mutex);
        for (;;) {
            const auto cached = cache->text_by_relative.find(relative);
            if (cached != cache->text_by_relative.end()) {
                ++cache->stats.text_hit_count;
                return cached->second;
            }
            if (cache->missing_relative.find(relative) != cache->missing_relative.end()) {
                ++cache->stats.missing_hit_count;
                return {};
            }
            const auto [loading_it, loading_inserted] =
                cache->loading_text_relative.insert(relative);
            if (loading_inserted) {
                (void)loading_it;
                ++cache->stats.text_uncached_lookup_count;
                break;
            }
            cache->changed.wait(lock);
        }
    }

    ScopedResourceCacheLoadOwner load_owner(cache.get(),relative,true);
    std::shared_ptr<const std::string> shared_text;
    const LocatedAsset located = read_bytes_uncached(relative);
    if (located.bytes) {
        shared_text = std::make_shared<const std::string>(located.bytes->begin(), located.bytes->end());
    }
    if (cache) {
        std::lock_guard<std::mutex> lock(cache->mutex);
        if (shared_text) {
            cache->text_by_relative[relative] = shared_text;
            ++cache->stats.text_store_count;
        } else {
            cache->missing_relative.insert(relative);
            ++cache->stats.missing_store_count;
        }
    }
    return shared_text;
}
