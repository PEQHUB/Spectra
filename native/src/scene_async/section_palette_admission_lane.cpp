#include "scene_async/section_palette_admission_lane.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "asset/model_geometry.h"
#include "diag/thread_cpu.h"
#include "mesh/block_render_resolver.h"
#include "mesh/palette_section_admission.h"
#include "scene/native_asset_mesh_table.h"
#include "scene/terrain_store.h"
#include "texture/texture_store.h"

namespace renderer::scene_async {

std::string section_palette_identity_key(
    const std::string_view dimension,
    const std::string_view section_key) {
    if (dimension.empty()) {
        return std::string(section_key);
    }
    return std::string(dimension) + "|" + std::string(section_key);
}

SectionPaletteAdmissionLane::SectionPaletteAdmissionLane()
    : block_render_cache_snapshot_(renderer::mesh::make_block_render_resolver_cache()),
      native_asset_mesh_cache_snapshot_(
          renderer::scene::make_native_asset_mesh_table_cache()) {}

SectionPaletteAdmissionLane::~SectionPaletteAdmissionLane() {
    stop();
}

void SectionPaletteAdmissionLane::configure(SectionPaletteAdmissionLaneConfig config) {
    config_ = config;
}

void SectionPaletteAdmissionLane::start() {
    std::unique_lock<std::mutex> lock(worker_lifecycle_mutex_);
    if (worker_running_) {
        return;
    }
    {
        std::lock_guard<std::mutex> assets_lock(assets_mutex_);
        asset_wait_stop_requested_ = false;
    }
    {
        std::lock_guard<std::mutex> prewarm_lock(asset_prewarm_mutex_);
        asset_prewarm_stop_requested_ = false;
    }
    {
        std::lock_guard<std::mutex> work_lock(work_mutex_);
        work_stop_requested_ = false;
        ++work_epoch_;
    }
    {
        std::lock_guard<std::mutex> inbox_lock(inbox_mutex_);
        ingest_stop_requested_ = false;
    }
    ready_queue_.reset_stop_requested();
    worker_running_ = true;
    workers_.clear();
    try {
        ingest_thread_ = std::thread(&SectionPaletteAdmissionLane::ingest_main, this);
        diag::name_thread(ingest_thread_, L"r2-ingest");
        const std::size_t count = worker_count();
        workers_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            workers_.emplace_back(&SectionPaletteAdmissionLane::worker_main, this, i);
            diag::name_thread(workers_.back(), (L"r2-mesh-" + std::to_wstring(i)).c_str());
        }
        asset_prewarm_worker_ = std::thread(&SectionPaletteAdmissionLane::asset_prewarm_main, this);
        diag::name_thread(asset_prewarm_worker_, L"r2-asset-prewarm");
        request_asset_prewarm();
    } catch (...) {
        {
            std::lock_guard<std::mutex> work_lock(work_mutex_);
            work_stop_requested_ = true;
            ++work_epoch_;
        }
        work_cv_.notify_all();
        {
            std::lock_guard<std::mutex> inbox_lock(inbox_mutex_);
            ingest_stop_requested_ = true;
        }
        inbox_cv_.notify_all();
        ready_queue_.request_stop();
        {
            std::lock_guard<std::mutex> prewarm_lock(asset_prewarm_mutex_);
            asset_prewarm_stop_requested_ = true;
        }
        asset_prewarm_cv_.notify_all();
        lock.unlock();
        if (ingest_thread_.joinable()) {
            ingest_thread_.join();
        }
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        if (asset_prewarm_worker_.joinable()) {
            asset_prewarm_worker_.join();
        }
        lock.lock();
        workers_.clear();
        worker_running_ = false;
        throw;
    }
}

void SectionPaletteAdmissionLane::stop() {
    {
        std::lock_guard<std::mutex> lock(worker_lifecycle_mutex_);
        if (!worker_running_) {
            compile_journal_.clear();
            workers_.clear();
            ready_queue_.request_stop();
            ready_queue_.clear();
            ready_queue_.reset_stop_requested();
            {
                std::lock_guard<std::mutex> assets_lock(assets_mutex_);
                asset_wait_stop_requested_ = false;
            }
            return;
        }
        ready_queue_.request_stop();
        {
            std::lock_guard<std::mutex> work_lock(work_mutex_);
            work_stop_requested_ = true;
            ++work_epoch_;
        }
    }
    work_cv_.notify_all();
    {
        std::lock_guard<std::mutex> inbox_lock(inbox_mutex_);
        ingest_stop_requested_ = true;
    }
    inbox_cv_.notify_all();
    {
        std::lock_guard<std::mutex> assets_lock(assets_mutex_);
        asset_wait_stop_requested_ = true;
    }
    {
        std::lock_guard<std::mutex> prewarm_lock(asset_prewarm_mutex_);
        asset_prewarm_stop_requested_ = true;
    }
    asset_prewarm_cv_.notify_all();
    if (ingest_thread_.joinable()) {
        ingest_thread_.join();
    }
    for (std::thread& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    if (asset_prewarm_worker_.joinable()) {
        asset_prewarm_worker_.join();
    }
    {
        std::lock_guard<std::mutex> lock(worker_lifecycle_mutex_);
        workers_.clear();
        worker_running_ = false;
        {
            std::lock_guard<std::mutex> inbox_lock(inbox_mutex_);
            inbox_.clear();
            inbox_section_count_ = 0;
            ingest_stop_requested_ = false;
        }
        compile_journal_.clear();
        ready_queue_.clear();
        ready_queue_.reset_stop_requested();
        {
            std::lock_guard<std::mutex> assets_lock(assets_mutex_);
            asset_wait_stop_requested_ = false;
        }
        {
            std::lock_guard<std::mutex> work_lock(work_mutex_);
            work_stop_requested_ = false;
            ++work_epoch_;
        }
        {
            std::lock_guard<std::mutex> prewarm_lock(asset_prewarm_mutex_);
            asset_prewarm_stop_requested_ = false;
            asset_prewarm_requested_ = false;
            asset_prewarm_running_ = false;
        }
    }
}

void SectionPaletteAdmissionLane::clear_all() {
    clear_world_authority();
    authority_transactions_.reset();
    {
        std::lock_guard<std::mutex> lock(assets_mutex_);
        registry_snapshot_.reset();
        resource_stack_snapshot_.reset();
        block_render_cache_snapshot_ = renderer::mesh::make_block_render_resolver_cache();
        native_asset_mesh_cache_snapshot_ =
            renderer::scene::make_native_asset_mesh_table_cache();
        textures_snapshot_.reset();
        current_resource_generation_ = 0;
        registry_resource_generation_ = 0;
        resource_stack_generation_ = 0;
    }
    request_asset_prewarm();
    notify_retry_progress();
}

void SectionPaletteAdmissionLane::submit_terrain_packet(TerrainPacket packet) noexcept {
    const std::uint32_t sections = packet.section_count;
    try {
        {
            std::lock_guard<std::mutex> lock(inbox_mutex_);
            inbox_.push_back(std::move(packet));
            inbox_section_count_ += sections;
            inbox_peak_section_count_ =
                std::max(inbox_peak_section_count_, inbox_section_count_);
        }
        inbox_cv_.notify_one();
    } catch (...) {
        note_failed_sections(std::max<std::uint64_t>(1, sections));
    }
}

std::vector<std::uint8_t> SectionPaletteAdmissionLane::take_packet_bytes() noexcept {
    std::lock_guard<std::mutex> lock(spare_bytes_mutex_);
    if (spare_bytes_.empty()) {
        return {};
    }
    std::vector<std::uint8_t> bytes = std::move(spare_bytes_.back());
    spare_bytes_.pop_back();
    return bytes;
}

void SectionPaletteAdmissionLane::note_failed_sections(const std::uint64_t count) noexcept {
    failed_section_count_.fetch_add(count, std::memory_order_relaxed);
}

void SectionPaletteAdmissionLane::rearm_identity(
    const std::string_view identity_key,
    const bool left_scene,
    const bool until_retry_progress,
    const std::optional<std::uint64_t> expected_sequence) {
    if (compile_journal_.rearm(
            identity_key, left_scene, until_retry_progress, expected_sequence)) {
        notify_work();
    }
}

bool SectionPaletteAdmissionLane::sequence_current(
    const std::string_view identity_key,
    const std::uint64_t sequence_id) const {
    return compile_journal_.sequence_current(identity_key, sequence_id);
}

bool SectionPaletteAdmissionLane::resource_generation_current(
    const std::uint64_t resource_generation) const {
    std::lock_guard<std::mutex> lock(assets_mutex_);
    if (current_resource_generation_ == 0) {
        return true;
    }
    return resource_generation == current_resource_generation_;
}

SectionPaletteReadyQueueSnapshot SectionPaletteAdmissionLane::ready_snapshot() const {
    return ready_queue_.counts_snapshot();
}

std::uint64_t SectionPaletteAdmissionLane::published_count() const {
    return published_count_.load(std::memory_order_relaxed);
}

std::uint64_t SectionPaletteAdmissionLane::note_published() {
    return published_count_.fetch_add(1, std::memory_order_relaxed) + 1;
}

std::uint64_t SectionPaletteAdmissionLane::note_publish_stale_skip() {
    return publish_stale_skip_count_.fetch_add(1, std::memory_order_relaxed) + 1;
}

std::uint64_t SectionPaletteAdmissionLane::note_publish_authority_skip() {
    return publish_authority_skip_count_.fetch_add(1, std::memory_order_relaxed) + 1;
}

std::uint64_t SectionPaletteAdmissionLane::note_publish_empty_skip() {
    return publish_empty_skip_count_.fetch_add(1, std::memory_order_relaxed) + 1;
}

std::uint64_t SectionPaletteAdmissionLane::note_publish_diagnostic_skip() {
    return publish_diagnostic_skip_count_.fetch_add(1, std::memory_order_relaxed) + 1;
}

SectionPalettePipelineCounts SectionPaletteAdmissionLane::pipeline_counts() const {
    const SectionCompileJournalSnapshot journal = compile_journal_.summary_snapshot();
    const renderer::scene::TerrainStoreCounts store = terrain_store_ != nullptr
        ? terrain_store_->counts()
        : renderer::scene::TerrainStoreCounts{};
    std::uint64_t inbox_sections = 0;
    {
        std::lock_guard<std::mutex> lock(inbox_mutex_);
        inbox_sections = inbox_section_count_;
    }
    SectionPalettePipelineCounts counts{};
    counts.queued_count = inbox_sections + store.waiting_section_count
        + journal.debt_count + journal.retry_wait_count;
    counts.worker_count = active_worker_count_.load(std::memory_order_relaxed);
    counts.ready_surface_count = ready_queue_.surface_ready_count();
    counts.no_surface_count = journal.resolved_no_surface_count + store.settled_empty_count;
    counts.meshed_total_count = meshed_section_count_.load(std::memory_order_relaxed);
    counts.failed_total_count = failed_section_count_.load(std::memory_order_relaxed);
    std::shared_ptr<renderer::scene::NativeAssetMeshTableCache> mesh_cache;
    {
        std::lock_guard<std::mutex> assets_lock(assets_mutex_);
        mesh_cache = native_asset_mesh_cache_snapshot_;
    }
    counts.omitted_block_count = omitted_blocks_.load(std::memory_order_relaxed);
    counts.unmapped_emitter_state_count =
        renderer::scene::native_asset_mesh_table_cache_stats(mesh_cache).unmapped_emitter_state_count;
    return counts;
}

void SectionPaletteAdmissionLane::log_line(const std::string& line) const {
    if (config_.log_line != nullptr) {
        config_.log_line(config_.log_user, line);
    }
}

// One mesh worker per two hardware threads (a worker per core where cores
// run two threads). More workers mesh no faster and slow the threads that
// share their cores, the render thread among them.
std::size_t SectionPaletteAdmissionLane::worker_count() const {
    constexpr std::size_t kMinMeshWorkers = 2;
    return std::max<std::size_t>(kMinMeshWorkers, std::thread::hardware_concurrency() / 2);
}

bool SectionPaletteAdmissionLane::assets_ready_locked() const {
    return registry_snapshot_ != nullptr
        && resource_stack_snapshot_ != nullptr
        && !resource_stack_snapshot_->empty()
        && textures_snapshot_ != nullptr;
}

bool SectionPaletteAdmissionLane::assets_ready_for_generation_locked(
    const std::uint64_t resource_generation) const {
    if (!assets_ready_locked()) {
        return false;
    }
    if (resource_generation == 0) {
        return current_resource_generation_ == 0;
    }
    return registry_resource_generation_ == resource_generation
        && resource_stack_generation_ == resource_generation;
}

bool SectionPaletteAdmissionLane::resource_generation_stale_locked(
    const std::uint64_t resource_generation) const {
    return current_resource_generation_ != 0
        && resource_generation != 0
        && resource_generation < current_resource_generation_;
}

void SectionPaletteAdmissionLane::request_asset_prewarm() {
    {
        std::lock_guard<std::mutex> lock(asset_prewarm_mutex_);
        request_asset_prewarm_locked();
    }
    asset_prewarm_cv_.notify_all();
}

void SectionPaletteAdmissionLane::request_asset_prewarm_locked() {
    ++asset_prewarm_generation_;
    asset_prewarm_requested_ = true;
}

void SectionPaletteAdmissionLane::asset_prewarm_main() {
    for (;;) {
        std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> registry_snapshot;
        std::shared_ptr<const renderer::asset::ResourcePackStack> resource_stack_snapshot;
        std::shared_ptr<renderer::mesh::BlockRenderResolverCache> block_render_cache_snapshot;
        std::shared_ptr<renderer::scene::NativeAssetMeshTableCache>
            native_asset_mesh_cache_snapshot;
        std::uint64_t generation = 0;
        std::uint64_t resource_generation = 0;
        {
            std::unique_lock<std::mutex> lock(asset_prewarm_mutex_);
            asset_prewarm_cv_.wait(lock, [this] {
                return asset_prewarm_stop_requested_ || asset_prewarm_requested_;
            });
            if (asset_prewarm_stop_requested_) {
                return;
            }
            asset_prewarm_requested_ = false;
            asset_prewarm_running_ = true;
            generation = asset_prewarm_generation_;
        }

        std::shared_ptr<renderer::texture::TextureStore> textures_snapshot;
        {
            std::lock_guard<std::mutex> assets_lock(assets_mutex_);
            registry_snapshot = registry_snapshot_;
            resource_stack_snapshot = resource_stack_snapshot_;
            block_render_cache_snapshot = block_render_cache_snapshot_;
            native_asset_mesh_cache_snapshot = native_asset_mesh_cache_snapshot_;
            textures_snapshot = textures_snapshot_;
            resource_generation = current_resource_generation_;
        }

        if (registry_snapshot != nullptr
            && resource_stack_snapshot != nullptr
            && !resource_stack_snapshot->empty()
            && block_render_cache_snapshot != nullptr
            && native_asset_mesh_cache_snapshot != nullptr) {
            bool prewarm_stop_requested = false;
            bool prewarm_restart_requested = false;
            const auto prewarm_started = std::chrono::steady_clock::now();
            std::size_t prewarm_states = 0;
            const auto prewarm_cancelled = [&]() {
                {
                    std::lock_guard<std::mutex> lock(asset_prewarm_mutex_);
                    if (asset_prewarm_stop_requested_) {
                        prewarm_stop_requested = true;
                        return true;
                    }
                    if (asset_prewarm_generation_ != generation) {
                        asset_prewarm_requested_ = true;
                        prewarm_restart_requested = true;
                        return true;
                    }
                }
                return false;
            };

            const renderer::mesh::BlockModelResolver resolver =
                renderer::mesh::make_block_render_resolver(
                    *registry_snapshot,
                    resource_stack_snapshot->blockstates_source(),
                    block_render_cache_snapshot);
            const renderer::asset::ModelSource model_source =
                resource_stack_snapshot->model_source();
            const renderer::mesh::BlockStatesSource blockstates_source =
                resource_stack_snapshot->blockstates_source();
            const renderer::scene::NativeAssetMeshTableBuildInput::TextureMarksEmission texture_marks_emission =
                renderer::mesh::texture_emission_marks(textures_snapshot);
            const std::shared_ptr<const renderer::asset::CtmRules> ctm_rules =
                textures_snapshot != nullptr ? textures_snapshot->ctm_rules() : nullptr;
            std::unordered_set<std::string> warmed_model_ids;
            warmed_model_ids.reserve(registry_snapshot->entries.size());
            // The warmed models' textures and the fluids' (mesh/section_fluid_mesher.cpp).
            std::unordered_set<renderer::asset::TextureHandle> warmed_textures;
            for (const char* fluid : {"minecraft:block/water_still", "minecraft:block/water_flow",
                     "minecraft:block/lava_still", "minecraft:block/lava_flow"}) {
                warmed_textures.insert(renderer::asset::intern_texture(fluid));
            }
            std::vector<std::uint32_t> table_warm_ids;
            table_warm_ids.reserve(256);
            const auto flush_table_warm_ids = [&]() {
                if (table_warm_ids.empty()) {
                    return;
                }
                try {
                    (void)renderer::scene::build_native_asset_mesh_table(
                        renderer::scene::NativeAssetMeshTableBuildInput{
                            registry_snapshot->registry_generation,
                            resource_generation,
                            registry_snapshot.get(),
                            table_warm_ids,
                            blockstates_source,
                            model_source,
                            native_asset_mesh_cache_snapshot,
                            texture_marks_emission,
                            ctm_rules});
                } catch (...) {
                    // Missing or malformed assets remain fail-closed during admission.
                }
                table_warm_ids.clear();
            };
            for (std::size_t i = 0; i < registry_snapshot->entries.size(); ++i) {
                if (prewarm_cancelled()) {
                    break;
                }
                const renderer::seam::BlockStateEntry& entry =
                    registry_snapshot->entries[i];
                if (entry.is_air() || entry.block_name.empty()) {
                    continue;
                }

                const std::uint32_t block_state_id =
                    registry_snapshot->base_state_id + static_cast<std::uint32_t>(i);
                ++prewarm_states;
                table_warm_ids.push_back(block_state_id);
                if (table_warm_ids.size() >= 256u) {
                    flush_table_warm_ids();
                    if (prewarm_cancelled()) {
                        break;
                    }
                }
                const std::optional<std::vector<renderer::asset::ModelApplication>> applications =
                    resolver(block_state_id);
                if (!applications.has_value()) {
                    continue;
                }
                for (const renderer::asset::ModelApplication& application : *applications) {
                    if (application.model.empty()
                        || !warmed_model_ids.insert(application.model).second) {
                        continue;
                    }
                    if (prewarm_cancelled()) {
                        break;
                    }
                    try {
                        const std::shared_ptr<const std::vector<renderer::asset::BakedQuad>> quads =
                            renderer::mesh::resolve_cached_baked_model(
                            block_render_cache_snapshot,
                            application.model,
                            [&application, &model_source, &block_render_cache_snapshot] {
                                const renderer::asset::ResolvedBlockModel resolved =
                                    renderer::mesh::resolve_cached_resolved_block_model(
                                        block_render_cache_snapshot,
                                        application.model,
                                        model_source);
                                return std::make_shared<
                                    const std::vector<renderer::asset::BakedQuad>>(
                                    renderer::asset::bake_block_model(resolved));
                            });
                        if (quads != nullptr) {
                            for (const renderer::asset::BakedQuad& quad : *quads) {
                                if (quad.texture != renderer::asset::kNoTexture) {
                                    warmed_textures.insert(quad.texture);
                                }
                            }
                        }
                    } catch (...) {
                        // Missing or malformed models remain fail-closed during admission.
                    }
                }
                if (prewarm_stop_requested || prewarm_restart_requested) {
                    break;
                }
            }
            if (!prewarm_stop_requested && !prewarm_restart_requested) {
                flush_table_warm_ids();
            }
            // The tiles the packs' connected-texture rules put on faces in place of
            // the models' own (random and repeat variants among them), and the
            // repeat rules' stitched sheets.
            if (ctm_rules != nullptr) {
                for (const renderer::asset::CtmRule& rule : ctm_rules->rules()) {
                    for (const renderer::asset::CtmTile& tile : rule.tiles) {
                        if (tile.kind == renderer::asset::CtmTile::Kind::Texture
                            && tile.texture != renderer::asset::kNoTexture) {
                            warmed_textures.insert(tile.texture);
                        }
                    }
                    if (rule.repeat_sheet != renderer::asset::kNoTexture) {
                        warmed_textures.insert(rule.repeat_sheet);
                    }
                }
            }
            // The textures decoded here, and not by the first section to show each,
            // whose mesh a pack's maps held up to a tenth of a second (12-04 load):
            // on helpers below normal priority, which a world's load outruns.
            const auto textures_started = std::chrono::steady_clock::now();
            std::size_t textures_warmed = 0;
            if (textures_snapshot != nullptr && !prewarm_stop_requested && !prewarm_restart_requested) {
                const std::vector<renderer::asset::TextureHandle> handles(warmed_textures.begin(), warmed_textures.end());
                textures_warmed = handles.size();
                std::atomic<std::size_t> next{0};
                std::atomic<bool> cancel{false};
                std::mutex done_mutex;
                std::condition_variable done_cv;
                std::size_t done = 0;
                const auto warm = [&]() noexcept {
                    for (std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
                         index < handles.size() && !cancel.load(std::memory_order_relaxed);
                         index = next.fetch_add(1, std::memory_order_relaxed)) {
                        try {
                            (void)textures_snapshot->acquire(handles[index]);
                        } catch (...) {
                            // Its first section loads it, as before.
                        }
                    }
                };
                std::vector<std::thread> helpers;
                try {
                    for (std::size_t i = 0; i < std::max<std::size_t>(1, worker_count()); ++i) {
                        helpers.emplace_back([&]() noexcept {
#if defined(_WIN32)
                            (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
                            warm();
                            {
                                std::lock_guard<std::mutex> lock(done_mutex);
                                ++done;
                            }
                            done_cv.notify_one();
                        });
                    }
                } catch (...) {
                    // Fewer helpers; with none, this thread decodes them.
                }
                if (helpers.empty()) {
                    warm();
                } else {
                    std::unique_lock<std::mutex> lock(done_mutex);
                    while (done < helpers.size()) {
                        done_cv.wait_for(lock, std::chrono::milliseconds(20));
                        lock.unlock();
                        if (!cancel.load(std::memory_order_relaxed) && prewarm_cancelled()) {
                            cancel.store(true, std::memory_order_relaxed);
                        }
                        lock.lock();
                    }
                }
                for (std::thread& helper : helpers) {
                    helper.join();
                }
            }
            if (!prewarm_stop_requested && !prewarm_restart_requested) {
                log_line("ASSET_PREWARM resourceGeneration=" + std::to_string(resource_generation)
                    + " states=" + std::to_string(prewarm_states) + " models=" + std::to_string(warmed_model_ids.size())
                    + " textures=" + std::to_string(textures_warmed) + " texturesUs="
                    + std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - textures_started).count())
                    + " micros=" + std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - prewarm_started).count()));
            }
            if (prewarm_stop_requested) {
                return;
            }
        }

        {
            std::lock_guard<std::mutex> lock(asset_prewarm_mutex_);
            if (asset_prewarm_generation_ == generation) {
                asset_prewarm_completed_generation_ = generation;
            }
            asset_prewarm_running_ = false;
        }
    }
}

}  // namespace renderer::scene_async
