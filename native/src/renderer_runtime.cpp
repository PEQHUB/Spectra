#include <array>
#include <jni.h>

#include <algorithm>
#include <cstdio>
#include <atomic>
#include <bit>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include "native_allocator.h"
#include "diag/engine_log.h"
#if RADSER2_GPU_COST
#include "diag/gpu_cost.h"
#endif
#include "diag/status_json.h"
#include "device/device_context.h"
#include "device/gpu_resources.h"
#include "device/gpu_labels.h"
#include "device/gpu_runtime.h"
#include "frame/chunk_publish_budget.h"
#include "frame/frame_gpu_timestamps.h"
#include "frame/frame_retire_queue.h"
#include "frame/section_visible_latency.h"
#include "frame/world_rt_descriptor_backend.h"
#include "frame/world_rt_descriptor_cache.h"
#include "frame/world_rt_bolt_pass.h"
#include "frame/world_rt_clouds.h"
#include "frame/world_rt_entities.h"
#include "frame/world_rt_particles.h"
#include "frame/world_rt_quad_blas.h"
#include "frame/water_waves.h"
#include "frame/world_rt_precipitation.h"
#include "frame/world_rt_weather.h"
#include "frame/minecraft_frame_pose_facts.h"
#include "frame/world_rt_exposure.h"
#include "frame/world_rt_frame_constants.h"
#include "frame/world_rt_frame_graph.h"
#include "frame/world_rt_frame_resources.h"
#include "frame/world_rt_lights_pass.h"
#include "frame/world_rt_sky_tables.h"
#include "frame/world_rt_minecraft_frame_facts.h"
#include "frame/world_rt_pipeline_cache.h"
#include "frame/world_rt_present_pass.h"
#include "frame/world_rt_reference.h"
#include "frame/world_rt_scene_selection.h"
#include "frame/world_rt_section_table.h"
#include "frame/world_rt_tlas.h"
#include "material/black_body_emitters.h"
#include "material/water_optics.h"
#include "present/frame_submit_context.h"
#include "present/present_context.h"
#include "present/dlssg_kernels.h"
#include "present/dxgi_presenter.h"
#include "present/frame_pacer.h"
#include "present/present_frame.h"
#include "scene/camera_basis.h"
#include "scene/committed_scene_generation.h"
#include "scene/scene_frame_root.h"
#include "scene/geometry_payload_hash.h"
#include "scene/gpu_hit_data.h"
#include "scene/section_authority.h"
#include "scene/section_geometry.h"
#include "scene/section_key.h"
#include "scene/section_opacity_micromap.h"
#include "scene/section_proxy_store.h"
#include "scene/section_trace_readiness.h"
#include "scene/section_coordinate.h"
using renderer::scene::camera_section_coordinate;
#include "scene/scene.h"
#include "scene/section_store.h"
#include "scene/terrain_store.h"
#include "scene/terrain_section_limits.h"
#include "scene/world_rt_material_layout.h"
#include "scene_async/chunk_publication_pump.h"
#include "scene_async/chunk_publication_worker.h"
#include "scene_async/region_column_reader.h"
#include "scene_async/scene_residency_gpu_lane.h"
#include "scene_async/scene_residency_proxy_batch.h"
#include "scene_async/section_palette_admission_lane.h"
#include "texture/texture_store.h"
#include "seam/packet_bytes.h"
#include "seam/packet_text.h"
#include "seam/packet_validation.h"
#include "seam/renderer_settings.h"
#include "seam/block_state_registry_decoder.h"
#include "seam/source_manifest_decoder.h"
#include "sky/end_sky.h"
#include "sky/prague_sky_gpu.h"
#include "asset/resource_pack_stack.h"
#include "mesh/block_render_resolver.h"
#include "mesh/palette_section_admission.h"
#include "ngx/dlss_rr.h"
#include "ngx/openrr.h"
#include "rtxpt/relief_surface.h"
#include "rtxpt/rtxpt_device.h"
#include "rtxpt/rtxpt_frame.h"

void update_present_camera(
    jdouble x,
    jdouble y,
    jdouble z,
    const float view_matrix[16],
    jfloat fov_degrees,
    jfloat aspect_ratio,
    jlong frame_id,
    std::string source,
    bool render_frame_source);

namespace {

using renderer::scene::CameraBasisInput;
using renderer::diag::escape_json;
using renderer::scene::geometry_hash;
using renderer::scene::GpuMaterial;
using renderer::scene::GpuQuadUv;
using renderer::scene::gpu_materials_from_records;
using renderer::scene::gpu_materials_from_record_range;
using renderer::scene::gpu_uvs_from_records;
using renderer::scene::gpu_uvs_from_record_range;
using renderer::scene::NativeSectionProxySlot;
using renderer::scene::SectionGpuDestroyContext;

renderer::device::GpuRuntimeContext gpu_runtime_context();
renderer::frame::WorldRtPipelineBackendContext world_rt_pipeline_backend_context(
    renderer::device::GpuRuntimeContext& runtime);
SectionGpuDestroyContext section_gpu_destroy_context();
void cleanup_pending_one_time_command_submissions(bool force_after_idle);
void cleanup_pending_scene_async_command_submissions(bool force_after_idle);
void destroy_all_world_frame_retire_queue_transients();
void destroy_gpu_allocator();
void abandon_frame_retire_queue();
bool host_composites_done();
void destroy_host_composite_semaphore();
std::uint64_t completed_frame_retire_timeline_value();
void publish_ready_native_section_proxy_resources();
void publish_priority_camera();
void consume_chunk_publication_worker_failure();

std::mutex g_mutex;
std::mutex g_scene_commit_mutex;
std::recursive_mutex g_device_terminal_mutex;
renderer::scene_async::ChunkPublicationWorkerGate
    g_chunk_publication_worker_gate;
std::filesystem::path g_game_dir;

renderer::device::DeviceContext g_device_context;
renderer::present::PresentContext g_present_context;
renderer::present::FrameSubmitContext g_frame_submit_context;
bool g_initialized = false;
bool g_present_available = false;
bool g_present_logged = false;
bool g_world_in_game = false;
bool g_native_device_blocked = false;
std::atomic_bool g_native_device_blocked_for_workers{false};
std::atomic_bool g_device_fault_captured{false};
bool g_uncommitted_renderer_init_abandoned = false;
uint64_t g_frame_index = 0;
// Bumped by every change of the light that no accumulated history can
// follow: a world transition, and a jump of the day time
// (note_day_time_jump). The temporal history key (and with it Ray
// Reconstruction's), the exposure adaptation and the radiance cache all
// restart with a new epoch.
uint64_t g_history_epoch = 0;
// PsychoVisual's eye adapts through portals (audit E §5); a new world, or a
// jump of the day time, starts it afresh.
uint64_t g_eye_epoch = 0;
// The eye's clock: the game time (seconds) and the wall time the last
// submitted frame's eye adapted to, and the reading the frame being recorded
// took, which becomes the baseline once that frame is submitted.
struct EyeClock {
    double game_seconds = 0.0;
    bool game_known = false;
    std::chrono::steady_clock::time_point wall{};
    bool wall_known = false;
};
EyeClock g_eye_clock;
EyeClock g_eye_clock_reading;
bool g_eye_clock_reading_taken = false;
// The overworld clock (ticks) of the last frame that read it.
std::uint64_t g_history_day_time = 0;
bool g_history_day_time_known = false;
// The clock moves a tick per game tick; a step larger than this between two
// frames (25 s of game time) is a /time set or a night slept through.
constexpr std::uint64_t k_history_day_time_jump_ticks = 500;
// 100 ticks are 1.5 degrees of the sun's turn, far more than the clock a frame
// reads moves in ordinary play.
constexpr std::uint64_t k_rr_respond_day_time_ticks = 100;
uint64_t g_world_rt_camera_debug_generation = std::numeric_limits<uint64_t>::max();
// Spectra's renderer settings, which outlive the renderer's restarts. The JNI
// setter and the frame both hold g_mutex.
renderer::seam::RendererSettings g_renderer_settings;
renderer::frame::WorldRtPipelineCache g_world_rt_pipeline_cache;
// The shader swap (Bench's serve step): the directory the pipeline's
// shaders come from, empty for the build's (WorldRtPipelineBackendContext),
// and each variant's first build, on a thread of its own so that the
// driver compiles them side by side without holding a frame.
std::filesystem::path g_shader_directory;
struct ShaderVariantWarm {
    std::filesystem::path directory;
    std::thread thread;
    std::atomic<bool> done{false};
};
std::vector<std::unique_ptr<ShaderVariantWarm>> g_shader_variant_warms;
// The material features the packs in use carry; the pipeline follows them
// (rebuild_world_rt_pipelines_to_features).
std::atomic<std::uint32_t> g_material_features{renderer::frame::kWorldRtMaterialAll};
// The packs' material features as the last session left them
// (<runtime dir>/material-features), which the pipeline is first built
// for: a launch with the same packs then builds it once, not again for
// their features when the world's first frame begins. All of them where
// no session left any.
std::filesystem::path g_material_features_path;
std::uint32_t g_remembered_material_features = renderer::frame::kWorldRtMaterialAll;

std::uint32_t read_remembered_material_features() noexcept {
    try {
        std::ifstream in(g_material_features_path);
        std::uint32_t features = 0;
        if (in >> features && features <= renderer::frame::kWorldRtMaterialAll) {
            return features;
        }
    } catch (...) {
    }
    return renderer::frame::kWorldRtMaterialAll;
}

void remember_material_features(const std::uint32_t features) noexcept {
    if (features == g_remembered_material_features || g_material_features_path.empty()) {
        return;
    }
    try {
        std::ofstream out(g_material_features_path, std::ios::trunc);
        out << features << '\n';
        if (out) {
            g_remembered_material_features = features;
        }
    } catch (...) {
    }
}
// The texture pages' heap (descriptor set 1) and their upload queue, shared by
// every texture store of the renderer's life; null until the device is up.
std::unique_ptr<renderer::texture::TextureUploads> g_texture_uploads;
// The sky's clouds' volumes (frame/world_rt_clouds.h) and their generations.
renderer::frame::WorldRtClouds g_world_rt_clouds;
std::uint64_t g_world_rt_cloud_generation = 0;
// Names each frame's builds of its own BLASes (entities, particles) for the
// TLAS (frame/world_rt_tlas.h, WorldRtFrameInstances::key).
uint64_t g_frame_instance_build_key = 0;

PFN_vkCreateAccelerationStructureKHR g_vkCreateAccelerationStructureKHR = nullptr;
PFN_vkDestroyAccelerationStructureKHR g_vkDestroyAccelerationStructureKHR = nullptr;
PFN_vkGetAccelerationStructureBuildSizesKHR g_vkGetAccelerationStructureBuildSizesKHR = nullptr;
PFN_vkCmdBuildAccelerationStructuresKHR g_vkCmdBuildAccelerationStructuresKHR = nullptr;
PFN_vkGetAccelerationStructureDeviceAddressKHR g_vkGetAccelerationStructureDeviceAddressKHR = nullptr;
PFN_vkCreateRayTracingPipelinesKHR g_vkCreateRayTracingPipelinesKHR = nullptr;
PFN_vkGetRayTracingShaderGroupHandlesKHR g_vkGetRayTracingShaderGroupHandlesKHR = nullptr;
PFN_vkGetRayTracingShaderGroupStackSizeKHR g_vkGetRayTracingShaderGroupStackSizeKHR = nullptr;
PFN_vkCmdTraceRaysKHR g_vkCmdTraceRaysKHR = nullptr;

bool g_rt_extensions_available = false;
bool g_rt_feature_ready = false;
bool g_memory_budget_extension_available = false;

std::string g_vulkan_api;
std::string g_world_state = "unknown";
std::string g_world_dimension;
std::atomic<uint64_t> g_world_session_generation{0};
std::atomic<uint64_t> g_active_resource_generation{0};
std::string g_frame_content_mode = "DIAGNOSTIC";
std::string g_frame_content_reason = "bootstrap";
std::uint32_t g_frame_content_mode_code = R2_MC_CONTENT_UNKNOWN;
std::uint64_t g_frame_content_reason_hash = std::numeric_limits<std::uint64_t>::max();
std::string g_native_device_blocked_reason;
bool g_present_camera_available = false;
uint64_t g_present_camera_frame_id = 0;
bool g_render_frame_camera_available = false;
uint64_t g_render_frame_camera_frame_id = 0;
std::string g_present_camera_source = "none";
float g_present_camera_x = 0.0f;
float g_present_camera_y = 0.0f;
float g_present_camera_z = 0.0f;
renderer::scene::CameraAxes g_present_camera_axes;
float g_present_camera_fov_degrees = 70.0f;
float g_present_camera_aspect_ratio = 16.0f / 9.0f;
// A camera a frame traced with, as update_present_camera received it.
struct PresentCamera {
    bool available = false;
    uint64_t frame_id = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    renderer::scene::CameraAxes axes{};
    float fov_degrees = 70.0f;
    float aspect_ratio = 16.0f / 9.0f;
};
// The motion vectors run to the previous camera, the last submitted frame's
// (GOAL.md G4), which the temporal history and Ray Reconstruction's hold. A
// recorded frame's camera becomes it when present submits the frame, with
// the pending temporal state; a frame dropped before that leaves it.
PresentCamera g_previous_present_camera;
PresentCamera g_recorded_present_camera;
renderer::frame::WorldRtTemporalFrameState g_world_rt_temporal_frame_state{};
renderer::frame::WorldRtTemporalFrameState g_pending_world_rt_temporal_frame_state{};
bool g_pending_world_rt_temporal_frame_state_valid = false;
std::string g_last_error;
std::string g_rt_unavailable_reason;


constexpr int k_world_rt_vertex_floats_per_quad = 12;
constexpr int k_world_rt_uv_floats_per_quad = 8;
constexpr int k_world_rt_material_ints_per_quad = 16;
constexpr int k_world_rt_sprite_record_ints = 4;
constexpr std::size_t k_section_resident_slot_capacity =
    renderer::scene::kTransitionalResidentSectionSlotCapacity;
constexpr int k_world_rt_section_selection_capacity =
    renderer::scene::kTerrainSectionSelectionAbiCapacity;
constexpr int k_required_local_ring_radius_chunks = 2;
// What the scene holds across trips, the current dimension among them: the overworld,
// the Nether and the End. A fourth clears them.
constexpr std::size_t k_dimensions_held = 3;
constexpr int32_t k_world_rt_flag_translucent = 2;
constexpr int32_t k_world_rt_flag_cutout = 4;
constexpr int32_t k_world_rt_flag_fluid = 16;
constexpr int32_t k_world_rt_flag_light = 32;
constexpr int32_t k_world_rt_flag_texture_sampled = 64;
constexpr int32_t k_world_rt_flag_texture_fallback = 128;
constexpr int32_t k_world_rt_alpha_cutoff = 128;
constexpr int32_t k_sprite_flag_alpha_cutout = 2;
constexpr uint64_t k_one_time_command_wait_timeout_ns = 5'000'000'000ULL;
constexpr uint64_t k_world_rt_hitch_threshold_micros = 4'167ULL;
constexpr std::size_t k_background_palette_publish_budget = 128;
constexpr std::size_t k_background_proxy_publish_budget = 128;
constexpr std::uint64_t k_background_publication_wall_budget_micros = 2'000ULL;
constexpr std::uint64_t k_background_publication_primitive_budget = 2'000'000ULL;
constexpr std::uint64_t k_background_publication_upload_byte_budget =
    64ULL * 1024ULL * 1024ULL;
constexpr uint64_t k_fnv64_offset = 0xcbf29ce484222325ULL;
constexpr uint64_t k_fnv64_prime = 0x100000001b3ULL;
// beginFrame and present never throw to Java. FATAL: no later frame can
// present, because the device is blocked or the renderer is not up. FAILED:
// this frame is skipped, counted by reason (WorldFrameBegin,
// WorldFramePresent), and the next one tries again.
constexpr jint k_frame_disposition_fatal = 0;
constexpr jint k_frame_disposition_recorded = 1;
constexpr jint k_frame_disposition_submitted = 2;
constexpr jint k_frame_disposition_world_pending = 3;
constexpr jint k_frame_disposition_gpu_backpressure = 4;
constexpr jint k_frame_disposition_wsi_transient = 5;
constexpr jint k_frame_disposition_failed = 6;

using WorldRtFrameResources = renderer::frame::WorldRtFrameResources;
using WorldRtFrameResourceToken = renderer::frame::WorldRtFrameResourceToken;

renderer::frame::MinecraftFramePoseFacts g_minecraft_frame_pose_facts;
// Product WORLD selection must bind the complete compatible trace-ready set.
// Camera order is scheduling priority only; it is never a correctness subset.
// The count-bounded resident store remains transitional C3 debt; the separate
// selection limit is the explicit shader/TLAS ABI boundary. Crossing either
// keeps product readiness false rather than accepting clipped terrain.
// Resident terrain bytes are what the allocator's section pool holds, under
// the high/low-watermark SectionResidencyCoveragePolicy. C3 must make that byte
// policy and expected-set completeness the sole successful coverage owner.
// One image set per frame in flight (present/frame_submit_context.cpp).
constexpr std::size_t k_world_rt_frame_resource_pool_capacity = 2;
renderer::scene::SectionProxyStore g_native_section_proxy_store;
// Scene mutex: the residency horizon the mesh workers were last woken for.
int g_section_residency_horizon_woken = renderer::scene::kSectionResidencyUnlimitedHorizon;
// Publication worker only: when a limited horizon may next widen.
std::chrono::steady_clock::time_point g_section_residency_horizon_next_review{};
constexpr auto k_section_residency_horizon_review_interval = std::chrono::seconds(1);
// Set by the budget refresh while the section pool is over its high
// watermark; the publication worker then evicts.
std::atomic_bool g_section_residency_pressure_due{false};
renderer::scene::CommittedSceneGenerationOwner g_committed_scene_generation_owner;
// Retired proxy slots on their way from the scene-commit owner to the render
// thread, moved in only after a publication that no longer holds them.
// Never held across any other work.
std::mutex g_section_retire_mailbox_mutex;
std::vector<renderer::frame::FrameRetireBatch> g_section_retire_mailbox;
// The camera the workers prioritise around. The render thread publishes it
// through a seqlock of atomics; the publication worker applies it. beginFrame
// never waits on the scene mutex or a worker for it.
struct PriorityCameraHandoff {
    std::atomic<std::uint64_t> sequence{0};
    std::atomic<bool> available{false};
    std::atomic<std::uint64_t> dimension_hash{0};
    std::atomic<float> x{0.0f};
    std::atomic<float> y{0.0f};
    std::atomic<float> z{0.0f};
};
PriorityCameraHandoff g_priority_camera;
// The terrain block store: every section Minecraft's client holds
// (submitTerrainPacket), decoded by the section admission lane workers.
renderer::scene::TerrainStore g_terrain_store;
// Every renderer buffer and image comes from here. Owned through a raw
// pointer: destroy_all deletes it after the last allocation is gone, and a
// terminal teardown keeps it, never a destructor at library unload.
renderer::device::GpuAllocator* g_gpu_allocator = nullptr;
// The host memory the GPU's progress markers land in (device/gpu_labels.h), and
// where a device loss's fault record is kept.
renderer::device::BufferResource g_gpu_marker_buffer{};
std::filesystem::path g_fault_record_dir;
std::chrono::steady_clock::time_point g_gpu_memory_budget_last_refresh{};
constexpr auto k_gpu_memory_budget_refresh_interval = std::chrono::seconds(1);
renderer::scene_async::SceneResidencyGpuLane g_scene_residency_lane;
renderer::scene_async::ChunkPublicationWorker g_chunk_publication_worker;
// The external synchronization of both queues the renderer submits on
// (device/device_context.h): Minecraft's, which Minecraft's own submits,
// presents and idles take it for too (renderer.mixin.*LockMixin, through
// lockHostQueue), and the renderer's own.
std::recursive_mutex g_vulkan_queue_mutex;
// NVRHI's device over the shared one, on Minecraft's queue: RTXPT's passes
// record on it (GOAL.md, "Architecture"). Its submissions hold
// g_vulkan_queue_mutex like the renderer's own.
renderer::rtxpt::RtxptDevice g_rtxpt_device;
// RTXPT's path tracer in the frame (rtxpt/rtxpt_frame.h), made in the mode
// the settings ask for (follow_path_tracer_setting): the frames it traces
// skip the GLSL trace. Its real-time passes go on into Ray Reconstruction and
// frame generation; its reference mode skips both. The rows whose emitters
// its bake draws, kept so a frame allocates nothing. The tracer last
// followed, none before the first frame; and a switch's reset of Ray
// Reconstruction's history, which its next evaluation takes.
renderer::rtxpt::RtxptFrame g_rtxpt_frame;
bool g_rtxpt_trace = false;
// The menu reads the bias from the last trace without querying NGX on the UI thread.
std::atomic<float> g_texture_lod_bias{std::numeric_limits<float>::quiet_NaN()};
// Vanilla's weather falls in this frame (setHostWeatherWanted).
std::atomic<bool> g_host_weather_wanted{false};
// The world loader holds its screen and nothing is traced (setWorldLoading).
std::atomic<bool> g_world_loading{false};
// A world's load traces its warm-up frames under its screen (WorldLoader).
std::atomic<bool> g_world_warming{false};
renderer::rtxpt::RtxptMode g_rtxpt_mode = renderer::rtxpt::RtxptMode::reference;
std::vector<renderer::rtxpt::EmitterRow> g_rtxpt_emitter_rows;
std::optional<renderer::seam::PathTracer> g_path_tracer_followed;
bool g_rr_history_reset = false;
// Whether the held torches and the flashlight shone in the last frame Ray
// Reconstruction took (note_camera_lights).
std::array<bool, 2> g_rr_camera_lights{};
bool g_rr_camera_lights_known = false;
// Whether a bolt's sky flash and its own flash shone in that frame
// (note_lightning).
std::array<bool, 2> g_rr_lightning{};
bool g_rr_lightning_known = false;
// The frames Ray Reconstruction still takes its responsivity mask for after
// the light changed at once (rr_respond), and how many a change takes (owner,
// 11-06: "flash the entire screen to force it ... Perhaps flash it for say 16
// frames?").
std::uint32_t g_rr_responsive_frames = 0;
constexpr std::uint32_t k_rr_responsive_frames = 16;
// Whether a real-time frame has made the sky's map (shaders/world_rt.rgen,
// CLOUD_ENV): the first makes it whole.
bool g_cloud_environment_made = false;
// The water's surface about the camera, RTXPT's, made with its frame
// (rtxpt/water_surface.h), and the field of waves its rays and mesh read
// (rtxpt/water_wave_field.h).
renderer::rtxpt::WaterSurface g_water_surface;
renderer::rtxpt::WaterWaveField g_water_waves;
// Ultra relief's carved sections near the camera, true geometry in place of the
// bridge's march (rtxpt/relief_surface.h).
renderer::rtxpt::ReliefSurface g_relief_surface;
// Only the trace submit consumes the relief builds. A separate light bake
// can advance the retire timeline even when the trace never submits.
bool g_relief_submitted = true;
#if RADSER2_GPU_COST
// Dev builds: the per-pixel cost cells of the frame being recorded, 0 for
// none (diag/gpu_cost.h).
std::uint64_t g_gpu_cost_frame = 0;
#endif

// RTXPT's real-time passes trace the frame.
bool rtxpt_realtime() {
    return g_rtxpt_trace && g_rtxpt_mode == renderer::rtxpt::RtxptMode::realtime;
}

// The frame lays the clouds in view through the clouds' view (High cloud
// quality, frame/world_rt_clouds.h): RTXPT's real time at a render the view
// holds.
bool cloud_view_quarter(const std::uint32_t width, const std::uint32_t height) {
    return g_renderer_settings.visuals.cloud_quality != 0 && rtxpt_realtime()
        && width <= renderer::frame::kWorldRtCloudViewWidth && height <= renderer::frame::kWorldRtCloudViewHeight;
}

// Terrain seam lane: applies CHUNK_COLUMN packets to g_terrain_store and
// resolves + meshes sections against native's block-state id space and the
// selected resource-pack source manifest.
renderer::scene_async::SectionPaletteAdmissionLane g_section_palette_admission_lane;
constexpr std::size_t k_section_palette_publication_stage_batch_size = 16;

renderer::frame::WorldRtFrameResourcePool g_present_trace_resource_pool;
WorldRtFrameResourceToken g_present_trace_prepared_resource_token;
bool g_world_rt_frame_resource_prewarm_deferred = false;
// The shape the pool was last prewarmed for; a frame that needs another one
// prewarms first, so R or O changes recreate the slots.
renderer::frame::WorldRtFrameResourceShape g_world_rt_frame_resource_prewarm_shape{};
// The one deferred-destruction queue (frame/frame_retire_queue.h).
renderer::frame::FrameRetireThread g_frame_retire_thread;
// Each frame's light tree top over the sections that hold lights
// (frame/world_rt_lights_pass.h).
renderer::frame::WorldRtLightsPass g_world_rt_lights_pass;

renderer::frame::WorldRtExposure g_world_rt_exposure;
renderer::frame::WorldRtPresentPass g_world_rt_present_pass;
// The bench's converged reference, its burst's mean, their statistics'
// readback and the exposure hold (frame/world_rt_reference.h), requested from
// the client thread. A statistics request is numbered (0: none); the frame
// index of the frame that began recording the reference's state, which its
// submit commits.
renderer::frame::WorldRtReference g_world_rt_reference;
// The sky's tables each frame makes before its rays (frame/world_rt_sky_tables.h).
renderer::frame::WorldRtSkyTablesPass g_world_rt_sky_tables;
// The lightning's pass (frame/world_rt_bolt_pass.h).
renderer::frame::WorldRtBoltPass g_world_rt_bolt;
std::atomic<bool> g_reference_requested{false};
std::atomic<bool> g_burst_requested{false};
std::atomic<std::uint64_t> g_reference_statistics_request{0};
std::uint64_t g_reference_begun_frame = UINT64_MAX;
std::atomic<bool> g_exposure_hold_requested{false};
std::atomic<std::uint32_t> g_reference_frames{0};
// One TLAS and one section table per frame submit slot (frame/world_rt_tlas.h,
// frame/world_rt_section_table.h).
std::vector<renderer::frame::WorldRtTlas> g_world_rt_tlas_slots;
std::uint64_t g_world_rt_tlas_allocation_generation = 0;
// Each slot's TLAS and lighting binding snapshots, rewritten in place once
// the frame that used them let go, so a frame allocates none.
std::vector<std::shared_ptr<renderer::frame::WorldRtTlasGpuBindingSnapshot>> g_world_rt_tlas_bindings;
std::vector<std::shared_ptr<renderer::frame::WorldRtLightingGpuBindingSnapshot>>
    g_world_rt_lighting_bindings;
std::vector<renderer::frame::WorldRtSectionTable> g_world_rt_section_tables;
std::uint64_t g_world_rt_section_table_generation = 0;
renderer::frame::FrameGpuTimestamps g_frame_gpu_timestamps;
// The Prague sky's dataset (sky/prague_sky_gpu.h): read on the loader's
// thread, adopted by beginFrame once, freed only at teardown after idle.
renderer::sky::PragueSkyLoader g_prague_sky_loader;
std::unique_ptr<renderer::sky::PragueSkyGpu> g_prague_sky;
// Recorded frames whose sky left something out (frame/world_rt_sky.h).
struct SkyOmissionCounts {
    std::uint64_t without_dataset = 0;
    std::uint64_t without_day_time = 0;
};
SkyOmissionCounts g_sky_omission_counts;

// Stops the loader and lets go of the dataset. With the queues idle its
// buffers are freed; on an abandoned device they stay with the process like
// every other Vulkan object.
void release_prague_sky(const bool queues_idle) noexcept {
    g_prague_sky_loader.stop();
    std::unique_ptr<renderer::sky::PragueSkyGpu> untaken = g_prague_sky_loader.take();
    if (queues_idle && g_gpu_allocator != nullptr) {
        if (g_prague_sky != nullptr) {
            renderer::sky::destroy_prague_sky_gpu(*g_gpu_allocator, *g_prague_sky);
        }
        if (untaken != nullptr) {
            renderer::sky::destroy_prague_sky_gpu(*g_gpu_allocator, *untaken);
        }
    }
    g_prague_sky.reset();
}

// WORLD frames since the renderer started. Every begun frame ends as exactly
// one submit or one skip; skips are keyed by the reason the frame stopped.
struct WorldFrameAccounting {
    std::atomic<std::uint64_t> begun{0};
    std::atomic<std::uint64_t> submitted{0};
    std::atomic<std::uint64_t> skipped{0};
    std::map<std::string, std::uint64_t, std::less<>> skip_reasons;
    bool awaiting_present = false;
    // The committed scene the frame awaiting present traces.
    std::uint64_t recorded_world_generation = 0;
    std::uint64_t recorded_scene_generation = 0;
    bool recorded_traces_every_ready_section = false;
};
WorldFrameAccounting g_world_frames;
// Sections in CHUNK_COLUMN packets accepted by submitTerrainPacket since the
// renderer started.
std::atomic<std::uint64_t> g_sections_received{0};
void log_line(const std::string& line);

// The End's sky of the active resource generation (sky/end_sky.h), in a
// mapped buffer of two halves: each generation's grid goes into the half the
// last one did not use, so the frames still in flight keep reading theirs.
// Its address is 0 until a grid is written: the End then keeps its flat mean.
std::shared_ptr<const renderer::asset::ResourcePackStack> g_end_sky_stack;
std::uint64_t g_end_sky_stack_generation = 0;
std::uint64_t g_end_sky_generation = 0;
renderer::device::BufferResource g_end_sky_buffer;
std::uint32_t g_end_sky_half = 0;
std::uint64_t g_end_sky_address = 0;

// Render thread, under the renderer's lock: the active generation's grid,
// once the device can hold it. Allocates only the first time.
void prepare_end_sky() noexcept {
    if (g_end_sky_stack == nullptr || g_end_sky_generation == g_end_sky_stack_generation
        || g_gpu_allocator == nullptr || g_device_context.device == VK_NULL_HANDLE) {
        return;
    }
    g_end_sky_generation = g_end_sky_stack_generation;
    g_end_sky_address = 0;
    const std::optional<renderer::sky::EndSkyGrid> grid = renderer::sky::end_sky_grid(*g_end_sky_stack);
    if (!grid.has_value()) {
        log_line("END_SKY_TEXTURE_UNAVAILABLE resourceGeneration=" + std::to_string(g_end_sky_generation)
            + " the End's sky keeps its flat mean");
        return;
    }
    constexpr VkDeviceSize kHalf = sizeof(grid->cells);
    if (g_end_sky_buffer.buffer == VK_NULL_HANDLE) {
        renderer::device::GpuBufferDesc desc{};
        desc.size = 2 * kHalf;
        desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        desc.properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        try {
            g_end_sky_buffer = g_gpu_allocator->create_buffer(desc);
        } catch (...) {
            g_end_sky_buffer = {};
        }
        if (g_end_sky_buffer.buffer == VK_NULL_HANDLE || g_end_sky_buffer.mapped == nullptr) {
            if (g_end_sky_buffer.buffer != VK_NULL_HANDLE) {
                g_gpu_allocator->destroy_buffer(g_end_sky_buffer.buffer, g_end_sky_buffer.memory);
            }
            g_end_sky_buffer = {};
            log_line("END_SKY_BUFFER_UNAVAILABLE the End's sky keeps its flat mean");
            return;
        }
    }
    g_end_sky_half ^= 1u;
    std::memcpy(static_cast<std::byte*>(g_end_sky_buffer.mapped) + g_end_sky_half * kHalf, grid->cells.data(),
        static_cast<std::size_t>(kHalf));
    VkBufferDeviceAddressInfo address{};
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = g_end_sky_buffer.buffer;
    g_end_sky_address = vkGetBufferDeviceAddress(g_device_context.device, &address) + g_end_sky_half * kHalf;
}

// With the queues idle the buffer is freed; on an abandoned device it stays
// with the process like every other Vulkan object.
void release_end_sky(const bool queues_idle) noexcept {
    if (queues_idle && g_gpu_allocator != nullptr && g_end_sky_buffer.buffer != VK_NULL_HANDLE) {
        g_gpu_allocator->destroy_buffer(g_end_sky_buffer.buffer, g_end_sky_buffer.memory);
    }
    g_end_sky_buffer = {};
    g_end_sky_address = 0;
    g_end_sky_generation = 0;
    g_end_sky_stack.reset();
    g_end_sky_stack_generation = 0;
}
// Reads the world's columns from its region files, in singleplayer.
renderer::scene_async::RegionColumnReader g_region_column_reader({
    [](renderer::scene::TerrainColumn column, const std::uint64_t world_generation) {
        const std::uint32_t section_count = column.header.sectionCount;
        g_sections_received.fetch_add(section_count, std::memory_order_relaxed);
        renderer::scene_async::TerrainPacket packet{};
        packet.world_generation = world_generation;
        packet.received_at = std::chrono::steady_clock::now();
        packet.section_count = section_count;
        packet.read_column = std::make_unique<renderer::scene::TerrainColumn>(std::move(column));
        g_section_palette_admission_lane.submit_terrain_packet(std::move(packet));
    },
    [](const std::uint64_t dimension_id_hash, const int center_x, const int center_z, const int radius,
        const std::uint64_t world_generation) {
        renderer::scene_async::TerrainPacket packet{};
        packet.world_generation = world_generation;
        packet.view = renderer::scene_async::TerrainPacket::View{dimension_id_hash, center_x, center_z, radius};
        g_section_palette_admission_lane.submit_terrain_packet(std::move(packet));
    },
    [](const std::string& line) { log_line(line); },
    [](const std::uint64_t dimension_id_hash, const int x, const int z) {
        return g_terrain_store.holds_column(dimension_id_hash, x, z);
    }});
renderer::frame::SectionVisibleLatency g_section_visible_latency;

struct PreparedPresentTraceFrameResources {
    renderer::frame::WorldRtFrameResourceLease lease{};
    std::string skip_reason;
    bool acquired = false;
    bool reused = false;
    bool created = false;
};

std::string g_present_trace_last_error;
// Publications the frame selection has not applied yet. The publisher adds
// each one's changed slots under the commit lock; beginFrame takes them all in
// one short critical section.
struct PublishedSceneChanges {
    std::mutex mutex;
    // The newest publication.
    std::shared_ptr<const renderer::scene::CommittedSceneGeneration> generation;
    // Slots changed since beginFrame last took the changes, each once.
    std::vector<std::uint32_t> changed_slots;
    std::vector<std::uint8_t> changed_slot_marks;
    // The world or resource generation changed: start over from every slot.
    bool rebuild = true;
    // Publications the render thread let go of. The publisher destroys them,
    // so their O(N) destruction stays off the render thread.
    std::vector<std::shared_ptr<const renderer::scene::CommittedSceneGeneration>> released;
};
PublishedSceneChanges g_published_scene_changes;
// Render thread: the publication the frame selection follows, and the selection.
std::shared_ptr<const renderer::scene::CommittedSceneGeneration> g_frame_scene_generation;
renderer::frame::WorldRtSceneSelection g_world_rt_scene_selection;

void start_section_palette_admission_worker();
void stop_section_palette_admission_worker();
void start_chunk_publication_worker();
void stop_chunk_publication_worker();
void clear_section_palette_transient_work();
renderer::scene::SectionAuthorityDecision section_authority_decision(
    std::string_view section_key,
    renderer::scene::SectionSourcePath source);

renderer::frame::ChunkReadyPublishBudgets current_chunk_ready_publish_budgets() {
    if (g_world_loading.load(std::memory_order_relaxed)) {
        // Long rounds while no frame waits on the scene's lock; once the load's frames
        // trace under its screen (g_world_warming), one waits 4 ms at most.
        const std::uint64_t wall_micros = g_world_warming.load(std::memory_order_relaxed) ? 4'000ULL : 50'000ULL;
        return renderer::frame::ChunkReadyPublishBudgets{
            4096,
            4096,
            wall_micros,
            wall_micros,
            64ULL * k_background_publication_primitive_budget,
            64ULL * k_background_publication_upload_byte_budget,
            64ULL * k_background_publication_primitive_budget,
            64ULL * k_background_publication_upload_byte_budget};
    }
    return renderer::frame::ChunkReadyPublishBudgets{
        k_background_palette_publish_budget,
        k_background_proxy_publish_budget,
        k_background_publication_wall_budget_micros,
        k_background_publication_wall_budget_micros,
        k_background_publication_primitive_budget,
        k_background_publication_upload_byte_budget,
        k_background_publication_primitive_budget,
        k_background_publication_upload_byte_budget};
}

// Queues only: the render thread and lock holders never wait on the disk.
void log_line(const std::string& line) {
    renderer::diag::engine_log_line(line);
}

// The CPU's side of the world frames since the last CPU_PASSES line (µs):
// Minecraft's frame, from one beginFrame to the next, and its Java part, the
// frame less the native calls (beginFrame, its wait for the renderer's lock,
// and present) it began with; for each frame recorded, its beginFrame, the
// trace's part of its record and in that RTXPT's bake and the bake's lights;
// each present; and the frames skipped while the GPU still held both submit
// slots or every frame resource.
struct CpuFrameSamples {
    std::vector<std::uint64_t> period;
    std::vector<std::uint64_t> java;
    std::vector<std::uint64_t> native;
    std::vector<std::uint64_t> trace;
    std::vector<std::uint64_t> bake;
    std::vector<std::uint64_t> bake_lights;
    std::vector<std::uint64_t> present;
    std::size_t busy = 0;
};
CpuFrameSamples g_cpu_frames;
// The native calls since the last beginFrame began (µs).
std::uint64_t g_cpu_native_since_begin = 0;

// Once a second, the GPU time of the world frames completed since the last
// line: each pass's median (ms) over them (FrameGpuPassMicros; the camera's
// paths are the trace less its other passes; cloud_map and cloud_shadow lie
// within clouds), so any session shows where its time goes, a bench or not.
void log_gpu_passes_each_second() {
    static auto last = std::chrono::steady_clock::now();
    static std::size_t logged_next = 0;
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(1)) {
        return;
    }
    last = now;
    CpuFrameSamples cpu = std::move(g_cpu_frames);
    g_cpu_frames = {};
    const renderer::frame::FrameGpuTimestamps& timestamps = g_frame_gpu_timestamps;
    constexpr std::size_t capacity = renderer::frame::k_frame_gpu_pass_capacity;
    const std::size_t count = (timestamps.completed_next + capacity - logged_next) % capacity;
    std::array<std::vector<double>, 28> passes;
    for (std::size_t i = 0; i < count; ++i) {
        const renderer::frame::FrameGpuPassMicros& pass = timestamps.completed[(logged_next + i) % capacity];
        if (pass.whole == UINT64_MAX) {
            continue;
        }
        const std::uint64_t others = pass.clouds + pass.air + pass.cache + pass.particles + pass.overlay;
        const std::array<std::uint64_t, 28> micros{pass.whole, pass.trace,
            pass.trace > others ? pass.trace - others : 0, pass.clouds, pass.cloud_map, pass.cloud_shadow,
            pass.overlay, pass.air + pass.cache + pass.particles, pass.reconstruction, pass.tlas, pass.entities,
            pass.before_trace, pass.output, pass.rtxpt_build, pass.rtxpt_cache, pass.rtxpt_fill,
            pass.rtxpt_guides,
            pass.quad_uploads, pass.quad_builds, pass.water_surface, pass.output_meter,
            pass.output_glare, pass.output_bright, pass.output_detail, pass.output_veil, pass.output_present,
            pass.water_map, pass.water_light};
        for (std::size_t k = 0; k < micros.size(); ++k) {
            passes[k].push_back(static_cast<double>(micros[k]) / 1000.0);
        }
    }
    logged_next = timestamps.completed_next;
    // NEE-AT's bakes, on their own submissions, outside the frame's stamps.
    const std::vector<renderer::rtxpt::RtxptBakeSeconds> bakes = g_rtxpt_frame.take_bake_seconds();
    if (passes[0].empty()) {
        return;
    }
    const auto median = [](auto& values) {
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return static_cast<double>(values[values.size() / 2]);
    };
    std::array<double, 28> medians{};
    for (std::size_t k = 0; k < passes.size(); ++k) {
        medians[k] = median(passes[k]);
    }
    // entities: what precedes the TLAS's stamps (the entities' and
    // particles' uploads and BLAS builds); tlas: those stamps, which hold no
    // GPU work, the TLAS builds running within clouds (before_trace in
    // reference mode); before_trace: between them and the trace; output:
    // after Ray Reconstruction, the present pass and the meter.
    char line[512];
    std::snprintf(line, sizeof(line),
        "GPU_PASSES frames=%zu whole=%.2f trace=%.2f paths=%.2f clouds=%.2f cloud_map=%.2f cloud_shadow=%.2f "
        "overlay=%.2f air_cache_particles=%.2f rr=%.2f tlas=%.2f entities=%.2f before_trace=%.2f output=%.2f",
        passes[0].size(), medians[0], medians[1], medians[2], medians[3], medians[4], medians[5], medians[6],
        medians[7], medians[8], medians[9], medians[10], medians[11], medians[12]);
    log_line(line);
    // Within the entities' span, the output and RTXPT's build (the water
    // map, and the light the water scatters toward the camera under it).
    std::snprintf(line, sizeof(line),
        "FRAME_SPLIT frames=%zu quad_uploads=%.2f quad_builds=%.2f water_surface=%.2f "
        "meter=%.2f glare=%.2f bright=%.2f detail=%.2f veil=%.2f present=%.2f water_map=%.2f godrays=%.2f",
        passes[0].size(), medians[17], medians[18], medians[19], medians[20], medians[21], medians[22],
        medians[23], medians[24], medians[25], medians[26], medians[27]);
    log_line(line);
    const auto cpu_median = [&](std::vector<std::uint64_t>& micros) {
        return micros.empty() ? -1.0 : static_cast<double>(median(micros)) / 1000.0;
    };
    // Minecraft's frames as a frame time graph reads them: the 99th
    // percentile and the longest; and the spikes, frames past 1.5 times the
    // median and 2 ms over it, with their Java part's median.
    double period_p99 = -1.0;
    double period_max = -1.0;
    std::size_t spikes = 0;
    std::vector<std::uint64_t> spike_java;
    if (!cpu.period.empty() && cpu.java.size() == cpu.period.size()) {
        std::vector<std::uint64_t> sorted = cpu.period;
        std::sort(sorted.begin(), sorted.end());
        const std::uint64_t middle = sorted[sorted.size() / 2];
        period_p99 = static_cast<double>(sorted[std::min(sorted.size() - 1, sorted.size() * 99 / 100)]) / 1000.0;
        period_max = static_cast<double>(sorted.back()) / 1000.0;
        for (std::size_t i = 0; i < cpu.period.size(); ++i) {
            if (cpu.period[i] * 2 > middle * 3 && cpu.period[i] > middle + 2000) {
                ++spikes;
                spike_java.push_back(cpu.java[i]);
            }
        }
    }
    std::snprintf(line, sizeof(line),
        "CPU_PASSES frames=%zu recorded=%zu busy=%zu period=%.2f p99=%.2f max=%.2f spikes=%zu spike_java=%.2f "
        "java=%.2f native=%.2f trace=%.2f bake=%.2f bake_lights=%.2f present=%.2f",
        cpu.period.size(), cpu.native.size(), cpu.busy, cpu_median(cpu.period), period_p99, period_max, spikes,
        cpu_median(spike_java), cpu_median(cpu.java), cpu_median(cpu.native), cpu_median(cpu.trace),
        cpu_median(cpu.bake), cpu_median(cpu.bake_lights), cpu_median(cpu.present));
    log_line(line);
    if (rtxpt_realtime()) {
        // RTXPT's paths: its build, SHaRC's training with the camera's
        // clouds' march beside it and the resolve, its fill, the hit
        // distances' filter and the guides; the clouds over the view, with
        // the next frame's sky cube beside their launch (beside the guides
        // before, where a stamp between serialised them: +0.45 ms, 11-27),
        // are GPU_PASSES' overlay; and its bake's, -1 before any was read.
        using Bake = renderer::rtxpt::RtxptBakeSeconds;
        const auto bake_median = [&](float Bake::*stage) {
            if (bakes.empty()) {
                return -1.0;
            }
            std::vector<float> seconds;
            seconds.reserve(bakes.size());
            for (const Bake& bake : bakes) {
                seconds.push_back(bake.*stage);
            }
            return median(seconds) * 1000.0;
        };
        std::snprintf(line, sizeof(line),
            "RTXPT_PASSES frames=%zu build=%.2f cache=%.2f fill=%.2f guides=%.2f bakes=%zu bake=%.2f "
            "bake_environment=%.2f bake_lights=%.2f bake_local=%.2f",
            passes[0].size(), medians[13], medians[14], medians[15], medians[16], bakes.size(),
            bake_median(&Bake::whole), bake_median(&Bake::environment), bake_median(&Bake::lights),
            bake_median(&Bake::local));
        log_line(line);
    }
}

void set_error(const std::string& error) {
    if (g_native_device_blocked && !g_native_device_blocked_reason.empty()) {
        return;
    }
    g_last_error = error;
    log_line("ERROR " + error);
}

std::string g_last_frame_failure;

// The disposition of a frame that failed. A failure that repeats every frame
// is logged once.
jint frame_failed(const std::string& error) {
    if (error != g_last_frame_failure) {
        g_last_frame_failure = error;
        set_error(error);
    }
    return g_initialized && g_present_available && !g_native_device_blocked
        ? k_frame_disposition_failed
        : k_frame_disposition_fatal;
}

void check(VkResult result, const char* where) {
    if (result != VK_SUCCESS) {
        std::ostringstream out;
        out << where << " failed VkResult=" << static_cast<int>(result);
        if (result == VK_ERROR_DEVICE_LOST) {
            throw renderer::device::VulkanDeviceLostError(out.str());
        }
        throw std::runtime_error(out.str());
    }
}

bool reason_indicates_device_loss(std::string_view reason) {
    return reason.find("VK_ERROR_DEVICE_LOST") != std::string_view::npos
        || reason.find("VkResult=-4") != std::string_view::npos
        || reason.find("device-lost") != std::string_view::npos
        || reason.find("DEVICE_LOST") != std::string_view::npos;
}

const char* device_fault_address_type_name(VkDeviceFaultAddressTypeEXT type) {
    switch (type) {
        case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT:
            return "none";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:
            return "read-invalid";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:
            return "write-invalid";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:
            return "execute-invalid";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT:
            return "instruction-pointer-unknown";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT:
            return "instruction-pointer-invalid";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:
            return "instruction-pointer-fault";
        default:
            return "unknown";
    }
}

std::string device_fault_text(const char* text) {
    if (text == nullptr) {
        return {};
    }
    std::size_t length = 0;
    while (length < VK_MAX_DESCRIPTION_SIZE && text[length] != '\0') {
        ++length;
    }
    return std::string(text, length);
}

void capture_device_fault_info(std::string_view reason) {
    if (!reason_indicates_device_loss(reason)
        || g_device_context.device == VK_NULL_HANDLE
        || g_device_context.get_device_fault_info == nullptr) {
        return;
    }
    if (g_device_fault_captured.exchange(true, std::memory_order_acq_rel)) {
        return;
    }

    const std::scoped_lock terminal_lock(g_device_terminal_mutex);
    VkDeviceFaultCountsEXT counts{};
    counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
    const VkResult count_result = g_device_context.get_device_fault_info(
        g_device_context.device,
        &counts,
        nullptr);
    if (count_result != VK_SUCCESS) {
        log_line(
            "NATIVE_DEVICE_FAULT_QUERY_FAILED stage=counts VkResult="
            + std::to_string(static_cast<int>(count_result)));
        return;
    }

    std::vector<VkDeviceFaultAddressInfoEXT> address_infos(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor_infos(counts.vendorInfoCount);
    std::vector<std::uint8_t> vendor_binary(
        static_cast<std::size_t>(counts.vendorBinarySize));
    VkDeviceFaultInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
    info.pAddressInfos = address_infos.empty() ? nullptr : address_infos.data();
    info.pVendorInfos = vendor_infos.empty() ? nullptr : vendor_infos.data();
    info.pVendorBinaryData = vendor_binary.empty() ? nullptr : vendor_binary.data();
    const VkResult info_result = g_device_context.get_device_fault_info(
        g_device_context.device,
        &counts,
        &info);
    if (info_result != VK_SUCCESS) {
        log_line(
            "NATIVE_DEVICE_FAULT_QUERY_FAILED stage=info VkResult="
            + std::to_string(static_cast<int>(info_result)));
        return;
    }

    log_line(
        "NATIVE_DEVICE_FAULT description=\""
        + device_fault_text(info.description)
        + "\" addressCount="
        + std::to_string(address_infos.size())
        + " vendorCount="
        + std::to_string(vendor_infos.size())
        + " vendorBinaryBytes="
        + std::to_string(vendor_binary.size()));
    // The vendor's own record of the fault, for its tools.
    if (!vendor_binary.empty() && !g_fault_record_dir.empty()) {
        std::error_code ignored;
        std::filesystem::create_directories(g_fault_record_dir, ignored);
        const std::filesystem::path file = g_fault_record_dir
            / ("device-fault-"
                + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count())
                + ".bin");
        {
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(vendor_binary.data()),
                static_cast<std::streamsize>(vendor_binary.size()));
        }
        log_line("NATIVE_DEVICE_FAULT_RECORD file=" + file.string());
        // The newest four records stay; their names order them by time.
        std::vector<std::filesystem::path> records;
        for (const std::filesystem::directory_entry& entry :
             std::filesystem::directory_iterator(g_fault_record_dir, ignored)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("device-fault-", 0) == 0 && entry.path().extension() == ".bin") {
                records.push_back(entry.path());
            }
        }
        std::sort(records.begin(), records.end());
        for (std::size_t index = 0; index + 4 < records.size(); ++index) {
            std::filesystem::remove(records[index], ignored);
        }
    }
    for (std::size_t index = 0; index < address_infos.size(); ++index) {
        const VkDeviceFaultAddressInfoEXT& address = address_infos[index];
        log_line(
            "NATIVE_DEVICE_FAULT_ADDRESS index="
            + std::to_string(index)
            + " type="
            + device_fault_address_type_name(address.addressType)
            + " reportedAddress="
            + std::to_string(address.reportedAddress)
            + " precision="
            + std::to_string(address.addressPrecision));
    }
    for (std::size_t index = 0; index < vendor_infos.size(); ++index) {
        const VkDeviceFaultVendorInfoEXT& vendor = vendor_infos[index];
        log_line(
            "NATIVE_DEVICE_FAULT_VENDOR index="
            + std::to_string(index)
            + " description=\""
            + device_fault_text(vendor.description)
            + "\" code="
            + std::to_string(vendor.vendorFaultCode)
            + " data="
            + std::to_string(vendor.vendorFaultData));
    }
}

void mark_native_device_blocked(const std::string& reason) {
    g_chunk_publication_worker_gate.disable();
    {
        const std::scoped_lock terminal_lock(g_device_terminal_mutex);
        g_native_device_blocked_for_workers.store(true, std::memory_order_release);
    }
    if (g_native_device_blocked) {
        return;
    }
    log_line("NATIVE_DEVICE_BLOCKED " + reason);
    g_native_device_blocked = true;
    g_native_device_blocked_reason = reason;
    g_present_available = false;
    renderer::present::clear_present_frame_recorded(g_frame_submit_context);
    g_scene_residency_lane.stop();
    g_last_error = reason;
    log_line("ERROR " + reason);
    capture_device_fault_info(reason);
}

// Minecraft saw the device lost, in a wait or a submit of its own: the loss
// that reaches its crash report, which none of the renderer's calls need to
// have met. Writes what the renderer can tell of it before the process ends:
// the driver's fault record, and the last pass the GPU began.
void report_host_device_loss(const std::string& message) {
    log_line("NATIVE_HOST_DEVICE_LOST " + message);
    log_line("NATIVE_GPU_MARKERS " + renderer::device::describe_gpu_markers());
    capture_device_fault_info("VK_ERROR_DEVICE_LOST");
}

void require_native_device_not_blocked(const char* where) {
    const bool worker_reported_terminal =
        g_native_device_blocked_for_workers.load(std::memory_order_acquire);
    if (!g_native_device_blocked && !worker_reported_terminal) {
        return;
    }
    std::ostringstream out;
    out << where << " blocked because native device is blocked";
    if (!g_native_device_blocked_reason.empty()) {
        out << ": " << g_native_device_blocked_reason;
    } else if (worker_reported_terminal) {
        const std::string worker_failure =
            g_chunk_publication_worker_gate.take_failure();
        out << ": " << (worker_failure.empty()
            ? "background GPU worker reported terminal device loss"
            : worker_failure);
    }
    throw renderer::device::VulkanDeviceLostError(out.str());
}

void set_world_rt_failure(const std::string& stage, const std::string& error) {
    if (g_last_error != error) {
        log_line("WORLD_RT_FAILED stage=" + stage + " error=" + error);
    }
    g_last_error = error;
}

std::string jstring_to_string(JNIEnv* env, jstring value) {
    if (value == nullptr) {
        return {};
    }
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) {
        return {};
    }
    std::string result(chars);
    env->ReleaseStringUTFChars(value, chars);
    return result;
}

uint64_t fnv64_string(uint64_t hash, std::string_view value) {
    for (unsigned char c : value) {
        hash ^= c;
        hash *= k_fnv64_prime;
    }
    return hash;
}

int size_to_int(size_t size);

void drop_world_rt_pipeline_build() noexcept;
void abandon_world_rt_pipeline_threads() noexcept;
void join_shader_variant_warms() noexcept;
void drop_rtxpt_precompile() noexcept;
void abandon_rtxpt_precompile() noexcept;

void destroy_world_rt_pipeline_cache() {
    // A rebuild under way and the shader swap's builds use the pipeline's layout.
    drop_world_rt_pipeline_build();
    join_shader_variant_warms();
    renderer::frame::destroy_world_rt_pipeline_cache(
        g_world_rt_pipeline_cache,
        g_device_context.device,
        g_device_context.allocator);
}

SectionGpuDestroyContext section_gpu_destroy_context() {
    return SectionGpuDestroyContext{
        g_device_context.device,
        g_vkDestroyAccelerationStructureKHR,
        g_device_context.allocator,
        g_device_context.destroy_micromap};
}

void destroy_world_rt_tlas_slots();

void destroy_present_trace_resources() {
    destroy_world_rt_tlas_slots();
    renderer::device::GpuRuntimeContext context = gpu_runtime_context();
    renderer::frame::destroy_world_rt_frame_resource_pool(
        context,
        g_present_trace_resource_pool);
    g_present_trace_prepared_resource_token = {};
    g_world_rt_frame_resource_prewarm_deferred = false;
    g_world_rt_frame_resource_prewarm_shape = {};
}

// Adds a publication's changed slots to what beginFrame has not applied yet.
// Called under the commit lock, so publications arrive in order and each one's
// changed slots are relative to the one before.
void post_published_scene_changes_locked(
    std::shared_ptr<const renderer::scene::CommittedSceneGeneration> generation) {
    std::vector<std::shared_ptr<const renderer::scene::CommittedSceneGeneration>> released;
    {
        const std::scoped_lock changes_lock(g_published_scene_changes.mutex);
        PublishedSceneChanges& changes = g_published_scene_changes;
        const renderer::scene::CommittedSceneGeneration* previous = changes.generation.get();
        if (previous == nullptr
            || previous->world_generation != generation->world_generation
            || previous->resource_generation != generation->resource_generation) {
            changes.rebuild = true;
        }
        if (changes.rebuild) {
            for (const std::uint32_t slot_index : changes.changed_slots) {
                changes.changed_slot_marks[slot_index] = 0;
            }
            changes.changed_slots.clear();
        } else {
            const auto mark = [&changes](const std::size_t slot_index) {
                if (slot_index >= changes.changed_slot_marks.size()) {
                    changes.changed_slot_marks.resize(slot_index + 1u, 0);
                }
                if (changes.changed_slot_marks[slot_index] == 0) {
                    changes.changed_slot_marks[slot_index] = 1;
                    changes.changed_slots.push_back(static_cast<std::uint32_t>(slot_index));
                }
            };
            for (const std::size_t slot_index : generation->copied_slot_indices) {
                mark(slot_index);
            }
            // Slots past the new end left the scene.
            for (std::size_t slot_index = generation->active_slots.size();
                 slot_index < previous->active_slots.size();
                 ++slot_index) {
                mark(slot_index);
            }
        }
        released.swap(changes.released);
        released.push_back(std::move(changes.generation));
        changes.generation = std::move(generation);
    }
    // Destroyed here, outside the short lock.
    released.clear();
}

// Teardown: forgets the selection and every publication it followed.
void clear_world_rt_scene_selection() {
    std::vector<std::shared_ptr<const renderer::scene::CommittedSceneGeneration>> released;
    {
        const std::scoped_lock changes_lock(g_published_scene_changes.mutex);
        PublishedSceneChanges& changes = g_published_scene_changes;
        released.swap(changes.released);
        released.push_back(std::move(changes.generation));
        changes.changed_slots.clear();
        changes.changed_slot_marks.clear();
        changes.rebuild = true;
    }
    released.push_back(std::move(g_frame_scene_generation));
    g_world_rt_scene_selection.clear();
}

// What one beginFrame applied to the selection, and how long the selection
// took.
struct AppliedSceneChanges {
    bool rebuilt = false;
    std::size_t slots_evaluated = 0;
    std::uint64_t micros = 0;
};

// beginFrame: brings the selection up to the newest publication, evaluating
// only the slots that changed since the last frame (all of them only for a
// new world or resource generation).
AppliedSceneChanges apply_published_scene_changes() {
    AppliedSceneChanges applied{};
    std::shared_ptr<const renderer::scene::CommittedSceneGeneration> generation;
    std::vector<std::uint32_t> changed_slots;
    {
        const std::scoped_lock changes_lock(g_published_scene_changes.mutex);
        PublishedSceneChanges& changes = g_published_scene_changes;
        if (changes.generation == nullptr
            || (changes.generation == g_frame_scene_generation && !changes.rebuild)) {
            return applied;
        }
        generation = changes.generation;
        applied.rebuilt = changes.rebuild || g_frame_scene_generation == nullptr;
        changes.rebuild = false;
        changed_slots.swap(changes.changed_slots);
        for (const std::uint32_t slot_index : changed_slots) {
            changes.changed_slot_marks[slot_index] = 0;
        }
        if (g_frame_scene_generation != nullptr) {
            changes.released.push_back(std::move(g_frame_scene_generation));
        }
    }
    if (applied.rebuilt) {
        g_world_rt_scene_selection.rebuild(generation->active_slots);
        applied.slots_evaluated = generation->active_slots.size();
    } else {
        g_world_rt_scene_selection.apply(generation->active_slots, changed_slots);
        applied.slots_evaluated = changed_slots.size();
    }
    g_frame_scene_generation = std::move(generation);
    return applied;
}

// The only frame gate: a Minecraft camera for this frame and a world to trace.
bool world_frame_camera_and_world_present() {
    return g_render_frame_camera_available
        && g_present_camera_source == "render-frame-minecraft"
        && g_minecraft_frame_pose_facts.dimension_hash() != 0;
}

// Moves every slot the store retired into the render thread's mailbox.
// Called only right after a publication: the committed
// generation no longer holds those slots, so a frame that acquires its
// generation after the render thread took them cannot record them.
void post_retired_native_section_proxy_slots_locked() {
    std::vector<NativeSectionProxySlot>& retired =
        g_native_section_proxy_store.retired_slots();
    std::vector<renderer::frame::FrameRetireBatch> batches;
    batches.reserve(retired.size());
    for (NativeSectionProxySlot& slot : retired) {
        renderer::frame::FrameRetireBatch batch =
            renderer::scene::take_native_section_proxy_frame_retire_batch(slot);
        if (!renderer::frame::frame_retire_batch_empty(batch)) {
            batches.push_back(std::move(batch));
        }
    }
    retired.clear();
    const std::scoped_lock mailbox_lock(g_section_retire_mailbox_mutex);
    g_section_retire_mailbox.insert(
        g_section_retire_mailbox.end(),
        std::make_move_iterator(batches.begin()),
        std::make_move_iterator(batches.end()));
}

// Scene mutex held: claims read the store's horizon as it changes. A wider
// horizon makes held-back debt claimable, so the mesh workers wake.
void wake_mesh_workers_on_wider_horizon_locked() {
    const int horizon = g_native_section_proxy_store.residency_horizon_ring();
    if (horizon > g_section_residency_horizon_woken) {
        g_section_palette_admission_lane.notify_work();
    }
    g_section_residency_horizon_woken = horizon;
}

renderer::scene::CommittedScenePublishResult
publish_committed_native_section_proxy_scene_locked() {
    // Only the slots the store changed since the last publication are compared.
    const renderer::scene::SectionProxyRecordChanges& changes =
        g_native_section_proxy_store.record_changes();
    const renderer::scene::CommittedScenePublishResult result =
        g_committed_scene_generation_owner.publish(
            g_world_session_generation.load(std::memory_order_acquire),
            g_active_resource_generation.load(std::memory_order_acquire),
            g_native_section_proxy_store.generation(),
            g_native_section_proxy_store.access_generation(),
            g_native_section_proxy_store.active_slots(),
            changes.all ? nullptr : &changes.indices);
    if (result == renderer::scene::CommittedScenePublishResult::RejectedStale) {
        throw std::runtime_error("committed-scene-generation-publication-stale");
    }
    if (result == renderer::scene::CommittedScenePublishResult::Published) {
        // Only a publication takes the changes. After Unchanged they carry
        // over, so a record changed without a new store generation is still
        // compared by the next publication instead of staying stale.
        g_native_section_proxy_store.clear_record_changes();
        std::shared_ptr<const renderer::scene::CommittedSceneGeneration> generation =
            g_committed_scene_generation_owner.acquire();
        g_section_visible_latency.published(*generation);
        post_published_scene_changes_locked(std::move(generation));
    }
    post_retired_native_section_proxy_slots_locked();
    wake_mesh_workers_on_wider_horizon_locked();
    return result;
}

// A slot no committed generation ever held: no frame can have recorded it.
void destroy_native_section_proxy_slot(NativeSectionProxySlot& slot) {
    const std::scoped_lock terminal_lock(g_device_terminal_mutex);
    if (g_native_device_blocked_for_workers.load(std::memory_order_acquire)) {
        return;
    }
    const renderer::scene::SceneState scene_state{
        section_gpu_destroy_context()};
    scene_state.destroy_section_proxy(slot);
}

// Teardown, after the queue is idle: retired and active slots are destroyed
// directly.
void destroy_native_section_proxy_slots() {
    const std::scoped_lock scene_lock(g_scene_commit_mutex);
    g_committed_scene_generation_owner.reset();
    clear_world_rt_scene_selection();
    g_native_section_proxy_store.destroy_retired(destroy_native_section_proxy_slot);
    g_native_section_proxy_store.destroy_active(destroy_native_section_proxy_slot);
    wake_mesh_workers_on_wider_horizon_locked();
}

void destroy_scene_residency_lane_slots() {
    g_scene_residency_lane.clear();
}

std::uint64_t g_frame_generation_last_composited = 0;
double g_weather_sample_seconds = 0.0;
double g_last_fresh_composite = 0.0;

void invalidate_present_trace(std::string_view reason) {
    // A previous world's pixels and motion must never enter this one.
    // Retain per-image completion fences until outstanding GPU reads finish.
    g_present_context.host.latest_valid = false;
    g_present_context.host.latest_retire_value = 0;
    g_frame_generation_last_composited = 0;
    g_weather_sample_seconds = 0.0;
    g_last_fresh_composite = 0.0;
    renderer::present::dxgi_set_frame_source(nullptr);
    g_present_trace_last_error = std::string(reason);
}

// Ray Reconstruction's batch of retired features. enqueue_frame_retire_batch
// reserves room before it moves a batch in, so when this throws the queue
// does not hold the batch and Ray Reconstruction keeps the features.
bool enqueue_retired_ngx_features(renderer::frame::FrameRetireBatch&& batch) noexcept {
    try {
        g_frame_retire_thread.enqueue(std::move(batch));
        return true;
    } catch (...) {
        return false;
    }
}

// beginFrame's first step, before it acquires a committed generation. Every
// GPU owner retired since the last beginFrame is keyed on the last submitted
// frame: no frame is being recorded here, so every frame that could still
// reference those owners was submitted already or never will be. Only the
// mailbox's short lock is taken. Ray Reconstruction hands its own features
// over and keeps them while the queue cannot take them.
void hand_retired_gpu_owners_to_retire_thread() {
    // A frame recorded without a present yet could still be submitted after
    // this; its owners are keyed once it is submitted or dropped.
    if (renderer::present::present_frame_recorded(g_frame_submit_context)) {
        return;
    }
    renderer::ngx::rr_begin_frame(
        g_frame_submit_context.last_submitted_frame_retire_signal_value,
        &enqueue_retired_ngx_features);
    std::vector<renderer::frame::FrameRetireBatch> batches;
    {
        const std::scoped_lock mailbox_lock(g_section_retire_mailbox_mutex);
        batches.swap(g_section_retire_mailbox);
    }
    if (batches.empty()) {
        return;
    }
    const std::uint64_t retire_signal_value =
        g_frame_submit_context.last_submitted_frame_retire_signal_value;
    for (renderer::frame::FrameRetireBatch& batch : batches) {
        batch.retire_signal_value = retire_signal_value;
    }
    g_frame_retire_thread.enqueue(std::move(batches));
}

renderer::scene::SectionProxyRetireResult retire_native_section_proxy_by_identity_locked(
    std::string_view dimension,
    std::string_view section_key) {
    return g_native_section_proxy_store.retire_by_identity(dimension, section_key);
}

// Bulk-retire every resident proxy on a world/dimension change so old-dimension (or
// old-world) geometry does not linger - consuming the residency budget or bleeding into the
// new scene - the way vanilla replaces the ClientLevel. The destination dimension/world then
// re-streams its sections (the same fill path as the initial world load). The retired
// slots reach the frame-retire queue through the render thread's mailbox.
int retire_all_native_section_proxies_on_world_change(const char* reason) {
    const std::scoped_lock scene_lock(g_scene_commit_mutex);
    const int retired = g_native_section_proxy_store.retire_all_on_world_change();
    // A new world must publish an empty generation even when no old slots existed.
    publish_committed_native_section_proxy_scene_locked();
    if (retired == 0) {
        return 0;
    }
    log_line(std::string("NATIVE_RENDERER_NATIVE_SECTION_PROXY_WORLD_CHANGE_RETIRE retired=")
        + std::to_string(retired) + " reason=" + (reason == nullptr ? "" : reason));
    return retired;
}

void cancel_scene_transition_work(const char* reason) {
    clear_section_palette_transient_work();
    g_scene_residency_lane.clear();
    log_line(std::string("NATIVE_RENDERER_SCENE_TRANSITION_WORK_CANCELLED reason=")
        + (reason == nullptr ? "" : reason));
}

renderer::frame::WorldRtTlasDevice world_rt_tlas_device();

void destroy_world_rt_section_tables() {
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    for (renderer::frame::WorldRtSectionTable& table : g_world_rt_section_tables) {
        renderer::frame::destroy_world_rt_section_table(runtime, table);
    }
    g_world_rt_section_tables.clear();
}

// After the device is idle.
void destroy_world_rt_lights_pass() {
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    renderer::frame::destroy_world_rt_lights_pass(runtime, g_world_rt_lights_pass);
}

// After the device is idle, before NVRHI's device.
void destroy_rtxpt_frame() {
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    g_rtxpt_frame.destroy(runtime);
    g_relief_surface.destroy(world_rt_tlas_device(), &g_world_rt_scene_selection);
    g_water_surface.destroy(world_rt_tlas_device());
    g_water_waves.destroy(runtime);
#if RADSER2_GPU_COST
    renderer::diag::gpu_cost_destroy(runtime);
#endif
    g_rtxpt_trace = false;
    g_path_tracer_followed.reset();
}

// After the device is idle.
void destroy_world_rt_exposure() {
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    renderer::frame::destroy_world_rt_exposure(runtime, g_world_rt_exposure);
}

// After the device is idle.
void destroy_world_rt_present_pass() {
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    renderer::frame::destroy_world_rt_present_pass(runtime, g_world_rt_present_pass);
    renderer::frame::destroy_world_rt_reference(runtime, g_world_rt_reference);
    renderer::frame::destroy_world_rt_sky_tables(runtime, g_world_rt_sky_tables);
    renderer::frame::destroy_world_rt_bolt_pass(runtime, g_world_rt_bolt);
}

// After the device is idle.
void destroy_world_rt_tlas_slots() {
    const renderer::frame::WorldRtTlasDevice device = world_rt_tlas_device();
    for (renderer::frame::WorldRtTlas& tlas : g_world_rt_tlas_slots) {
        renderer::frame::destroy_world_rt_tlas(device, tlas);
    }
    g_world_rt_tlas_slots.clear();
    renderer::frame::destroy_world_rt_entities(device);
    renderer::frame::destroy_world_rt_particles(device);
    {
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        renderer::frame::destroy_world_rt_clouds(runtime, g_world_rt_clouds);
        renderer::frame::destroy_world_rt_weather(runtime);
    }
    g_world_rt_tlas_bindings.clear();
    g_world_rt_lighting_bindings.clear();
}

// The frame recorded for the slot will not be submitted: its TLAS build and
// its entity and particle uploads do not count. The lights pass and the section table
// leave nothing pending.
void release_and_abort_world_frame_after_command_reset(
    const std::uint32_t submit_slot_index) {
    if (submit_slot_index < g_world_rt_tlas_slots.size()) {
        renderer::frame::abort_world_rt_tlas(g_world_rt_tlas_slots[submit_slot_index]);
        renderer::frame::abort_world_rt_entities(submit_slot_index);
        renderer::frame::abort_world_rt_particles(submit_slot_index);
        renderer::frame::abort_world_rt_clouds(g_world_rt_clouds);
        renderer::frame::abort_world_rt_sky_tables(g_world_rt_sky_tables);
        return;
    }
    const std::string reason =
        "world-frame-pre-submit-cleanup-failed: no TLAS for submit slot "
        + std::to_string(submit_slot_index);
    mark_native_device_blocked(reason);
    throw std::runtime_error(reason);
}

void clear_device_init_projection() {
    g_vulkan_api.clear();
    g_rt_extensions_available = false;
    g_rt_feature_ready = false;
    g_memory_budget_extension_available = false;
    g_device_fault_captured.store(false, std::memory_order_release);
    g_rt_unavailable_reason.clear();
    g_vkCreateAccelerationStructureKHR = nullptr;
    g_vkDestroyAccelerationStructureKHR = nullptr;
    g_vkGetAccelerationStructureBuildSizesKHR = nullptr;
    g_vkCmdBuildAccelerationStructuresKHR = nullptr;
    g_vkGetAccelerationStructureDeviceAddressKHR = nullptr;
    g_vkCreateRayTracingPipelinesKHR = nullptr;
    g_vkGetRayTracingShaderGroupHandlesKHR = nullptr;
    g_vkGetRayTracingShaderGroupStackSizeKHR = nullptr;
    g_vkCmdTraceRaysKHR = nullptr;
}

void apply_device_init_result(const renderer::device::DeviceInitResult& result) {
    g_vulkan_api = result.vulkan_api;
    g_rt_extensions_available = result.rt_extensions_available;
    g_rt_feature_ready = result.rt_feature_ready;
    g_memory_budget_extension_available = result.memory_budget_extension_available;
    g_rt_unavailable_reason = result.rt_unavailable_reason;
    g_vkCreateAccelerationStructureKHR = result.ray_tracing.create_acceleration_structure;
    g_vkDestroyAccelerationStructureKHR = result.ray_tracing.destroy_acceleration_structure;
    g_vkGetAccelerationStructureBuildSizesKHR = result.ray_tracing.get_acceleration_structure_build_sizes;
    g_vkCmdBuildAccelerationStructuresKHR = result.ray_tracing.cmd_build_acceleration_structures;
    g_vkGetAccelerationStructureDeviceAddressKHR = result.ray_tracing.get_acceleration_structure_device_address;
    g_vkCreateRayTracingPipelinesKHR = result.ray_tracing.create_ray_tracing_pipelines;
    g_vkGetRayTracingShaderGroupHandlesKHR = result.ray_tracing.get_ray_tracing_shader_group_handles;
    g_vkGetRayTracingShaderGroupStackSizeKHR = result.ray_tracing.get_ray_tracing_shader_group_stack_size;
    g_vkCmdTraceRaysKHR = result.ray_tracing.cmd_trace_rays;
}

// The output extent O: the host ring image's, which the present pass fills.
VkExtent2D present_trace_output_extent() {
    return VkExtent2D{
        std::max<uint32_t>(1, g_present_context.swapchain_extent.width),
        std::max<uint32_t>(1, g_present_context.swapchain_extent.height)};
}

// The render extent R the trace runs at: NGX's for O while Ray
// Reconstruction runs on the frame (RR §3.2), O otherwise (GOAL.md G4).
VkExtent2D present_trace_render_extent() {
    return renderer::ngx::rr_render_extent(present_trace_output_extent());
}

double monotonic_seconds() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double>(now).count();
}

uint64_t elapsed_micros(const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(std::max<int64_t>(
        0,
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count()));
}

struct WorldRtNativeBeginFrameMicros {
    std::uint64_t palette_publish = 0;
    std::uint64_t priority_update = 0;
    std::uint64_t proxy_publish = 0;
    std::uint64_t selected_hit_data_prepare = 0;
    std::uint64_t selected_hit_data_advance = 0;
    std::uint64_t lighting_prepare = 0;
    std::uint64_t tlas_prepare = 0;
    std::uint64_t pipeline_prepare = 0;
    std::uint64_t frame_resources_prepare = 0;
    std::uint64_t constants_prepare = 0;
    std::uint64_t readiness = 0;
    std::uint64_t acquire = 0;
    std::uint64_t record = 0;
    std::uint64_t total = 0;
};

struct WorldRtNativePresentMicros {
    std::uint64_t submit = 0;
    std::uint64_t total = 0;
};

// Contiguous begin-frame segments: each mark records the time since the
// previous one, so the segments sum to the frame total. Labels are literals;
// nothing is formatted unless the frame is a hitch.
struct BeginFrameMarks {
    static constexpr std::size_t k_capacity = 32;
    std::array<const char*, k_capacity> labels{};
    std::array<std::uint64_t, k_capacity> micros{};
    std::size_t count = 0;
    std::chrono::steady_clock::time_point last{};

    void mark(const char* label) {
        const auto now = std::chrono::steady_clock::now();
        if (count < k_capacity) {
            labels[count] = label;
            micros[count] = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - last).count());
            ++count;
        }
        last = now;
    }

    std::string format() const {
        std::string out;
        for (std::size_t i = 0; i < count; ++i) {
            out += i == 0 ? "" : ",";
            out += labels[i];
            out += '=';
            out += std::to_string(micros[i]);
        }
        return out;
    }
};

void note_stage_elapsed(
    std::uint64_t& last_micros,
    std::uint64_t& max_micros,
    const std::chrono::steady_clock::time_point& started) {
    last_micros = elapsed_micros(started);
    max_micros = std::max(max_micros, last_micros);
}

void begin_world_rt_command_buffer(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo world_rt_begin_info{};
    world_rt_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    world_rt_begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &world_rt_begin_info), "vkBeginCommandBuffer world rt");
}

void log_world_rt_hitch(
    std::string_view stage,
    std::uint64_t elapsed,
    std::string_view detail) {
    if (elapsed < k_world_rt_hitch_threshold_micros) {
        return;
    }
    log_line("WORLD_RT_HITCH stage=" + std::string(stage)
        + " micros=" + std::to_string(elapsed)
        + " atUs=" + std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count())
        + " detail=" + std::string(detail));
}

void reset_temporal_frame_history() {
    renderer::present::reset_present_timing(g_present_context);
    renderer::frame::reset_world_rt_temporal_frame_state(g_world_rt_temporal_frame_state);
    renderer::frame::reset_world_rt_temporal_frame_state(g_pending_world_rt_temporal_frame_state);
    g_pending_world_rt_temporal_frame_state_valid = false;
}

void destroy_swapchain() {
    if (g_device_context.device == VK_NULL_HANDLE) {
        return;
    }
    renderer::present::free_swapchain_command_buffers(
        g_present_context,
        g_device_context.device,
        g_device_context.commands);
    renderer::present::destroy_swapchain(
        g_present_context,
        g_device_context.device,
        g_device_context.allocator);
}

void cleanup_pending_one_time_command_submissions(bool force_after_idle) {
    renderer::device::GpuRuntimeContext context = gpu_runtime_context();
    renderer::device::cleanup_one_time_command_retire_queue(
        context,
        renderer::device::one_time_command_retire_queue(g_device_context.commands),
        force_after_idle);
}

void cleanup_pending_scene_async_command_submissions(bool force_after_idle) {
    g_scene_residency_lane.cleanup_retire_queue(force_after_idle);
}

void abandon_blocked_renderer_teardown() {
    abandon_world_rt_pipeline_threads();
    abandon_frame_retire_queue();
    // The light tree's builder thread does CPU work alone.
    g_world_rt_lights_pass.builder.reset();
    g_committed_scene_generation_owner.reset();
    clear_world_rt_scene_selection();
    log_line(
        "NATIVE_SHUTDOWN_SKIPPED_DEVICE_DESTROY reason=" + g_native_device_blocked_reason
        + " pendingOneTimeCommands="
        + std::to_string(
            renderer::device::pending_one_time_commands(g_device_context.commands)));
    g_scene_residency_lane.abandon_without_gpu_cleanup();
    // Stores still held name it: it is lost with the device.
    (void)g_texture_uploads.release();
    abandon_rtxpt_precompile();
    g_rtxpt_frame.abandon();
    g_relief_surface.abandon();
    g_water_surface.abandon();
    g_water_waves.abandon();
#if RADSER2_GPU_COST
    renderer::diag::gpu_cost_abandon();
#endif
    g_rtxpt_trace = false;
    g_path_tracer_followed.reset();
    renderer::ngx::rr_abandon();
    release_prague_sky(false);
    release_end_sky(false);
    g_initialized = false;
    g_present_available = false;
    renderer::present::clear_present_frame_recorded(g_frame_submit_context);
}

void destroy_all() {
    consume_chunk_publication_worker_failure();
    stop_chunk_publication_worker();
    g_prague_sky_loader.stop();
    stop_section_palette_admission_worker();
    g_terrain_store.clear();
    g_scene_residency_lane.stop();
    consume_chunk_publication_worker_failure();
    if (g_uncommitted_renderer_init_abandoned) {
        (void)g_texture_uploads.release();
        log_line(
            "NATIVE_SHUTDOWN_SKIPPED_UNCOMMITTED_INIT_DRIVER_TEARDOWN"
            " reason=terminal-init-failure");
        g_initialized = false;
        g_present_available = false;
        renderer::present::clear_present_frame_recorded(g_frame_submit_context);
        return;
    }
    if (g_native_device_blocked) {
        abandon_blocked_renderer_teardown();
        return;
    }
    if (g_device_context.queue != VK_NULL_HANDLE) {
        // Every renderer submission goes on Minecraft's queue or the
        // renderer's own (device/device_context.h), so idling the two
        // suffices; vkDeviceWaitIdle would also need external synchronization
        // of queues nothing here locks (OpenRR's, ngx/openrr.h).
        VkResult idle = VK_SUCCESS;
        {
            const std::scoped_lock queue_lock(g_vulkan_queue_mutex);
            idle = vkQueueWaitIdle(g_device_context.queue);
            if (idle == VK_SUCCESS && g_device_context.build_queue != VK_NULL_HANDLE
                && g_device_context.build_queue != g_device_context.queue) {
                idle = vkQueueWaitIdle(g_device_context.build_queue);
            }
        }
        if (idle != VK_SUCCESS) {
            mark_native_device_blocked(
                "vkQueueWaitIdle shutdown failed VkResult="
                + std::to_string(static_cast<int>(idle)));
            abandon_blocked_renderer_teardown();
            return;
        }
    }
    // A host composite still pending would read the ring, descriptors and
    // pipeline and signal composite_done after they are destroyed: abandon
    // them like a blocked device instead.
    if (!host_composites_done()) {
        mark_native_device_blocked("host composite pending at shutdown");
        abandon_blocked_renderer_teardown();
        return;
    }
    // So would a presenter draw still copying frame generation's depth and
    // motion out of the ring images.
    if (!renderer::present::dxgi_draws_done(2'000'000'000ull)) {
        mark_native_device_blocked("presenter draw pending at shutdown");
        abandon_blocked_renderer_teardown();
        return;
    }
    // Device idle is proven: everything still queued for retirement is
    // destroyed here. Join background pipeline compile threads before tearing
    // down device resources.
    drop_world_rt_pipeline_build();
    join_shader_variant_warms();
    cleanup_pending_one_time_command_submissions(true);
    cleanup_pending_scene_async_command_submissions(true);
    destroy_all_world_frame_retire_queue_transients();
    drop_rtxpt_precompile();
    destroy_rtxpt_frame();
    renderer::rtxpt::destroy_rtxpt_device(g_rtxpt_device);
    renderer::ngx::rr_shutdown();
    renderer::present::streamline::finish_deferred_unload();
    destroy_present_trace_resources();
    release_prague_sky(true);
    release_end_sky(true);
    destroy_world_rt_pipeline_cache();
    destroy_world_rt_lights_pass();
    destroy_world_rt_exposure();
    destroy_world_rt_present_pass();
    destroy_world_rt_section_tables();
    g_committed_scene_generation_owner.reset();
    clear_world_rt_scene_selection();
    destroy_scene_residency_lane_slots();
    g_section_palette_admission_lane.clear_all();
    destroy_native_section_proxy_slots();
    destroy_host_composite_semaphore();
    destroy_swapchain();
    renderer::present::destroy_composite_pipeline(g_present_context, g_device_context.device);
    renderer::frame::destroy_frame_gpu_timestamps(
        g_frame_gpu_timestamps,
        g_device_context.device);
    renderer::present::destroy_frame_submit_context(
        g_frame_submit_context,
        g_device_context.device);
    renderer::device::destroy_command_context(g_device_context.device, g_device_context.commands);
    g_scene_residency_lane.destroy_command_context();
    // Every store is gone with the sections, block entities and frames that
    // held them.
    g_texture_uploads.reset();
    destroy_gpu_allocator();
    // Minecraft owns and destroys the shared device and instance.
    g_device_context.device = VK_NULL_HANDLE;
    g_present_context = {};
    renderer::device::reset_device_context(g_device_context);
    clear_device_init_projection();
    g_initialized = false;
    g_present_available = false;
    g_present_logged = false;
    renderer::present::clear_present_frame_recorded(g_frame_submit_context);
    g_active_resource_generation.store(0, std::memory_order_relaxed);
    g_scene_residency_lane.reset_counters();
    g_gpu_memory_budget_last_refresh = {};
}

void abandon_uncommitted_renderer_init(const std::string& error) {
    const std::string reason = "initRenderer failed before commit: " + error;
    g_uncommitted_renderer_init_abandoned = true;
    mark_native_device_blocked(reason);
    abandon_world_rt_pipeline_threads();
    abandon_rtxpt_precompile();
    g_frame_retire_thread.stop();
    stop_chunk_publication_worker();
    release_prague_sky(false);
    release_end_sky(false);
    stop_section_palette_admission_worker();
    g_scene_residency_lane.stop();
    g_world_rt_lights_pass.builder.reset();
    renderer::ngx::rr_abandon();
    g_initialized = false;
    g_present_available = false;
    renderer::present::clear_present_frame_recorded(g_frame_submit_context);
    log_line(
        "NATIVE_RENDERER_INIT_ABORTED_DRIVER_TEARDOWN"
        " reason=uncommitted-init"
        " detail=Vulkan objects intentionally retained until process exit");
}

void create_swapchain() {
    renderer::present::create_swapchain(
        g_present_context,
        g_device_context.device,
        *g_device_context.allocator);
    renderer::present::allocate_swapchain_command_buffers(
        g_present_context,
        g_device_context.device,
        g_device_context.commands);
}

void ensure_command_pool() {
    renderer::device::GpuRuntimeContext context = gpu_runtime_context();
    renderer::device::ensure_command_pool(context);
}

std::uint64_t g_host_composite_count = 0;
// Composites that had a traced image but could not record it; Java clears the
// target black for those frames.
std::atomic<std::uint64_t> g_host_composite_failed_count{0};

void create_host_composite_semaphore() {
    VkSemaphoreTypeCreateInfo type_info{};
    type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = 0;
    VkSemaphoreCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    create_info.pNext = &type_info;
    check(
        vkCreateSemaphore(g_device_context.device, &create_info, nullptr, &g_present_context.host.composite_done),
        "vkCreateSemaphore host composite done");
    g_present_context.host.composite_done_next_value = 0;
}

// Minecraft's submit may still read a host image and signal composite_done.
// True once every recorded composite has completed (or none exists).
bool host_composites_done() {
    renderer::present::HostCompositeState& host = g_present_context.host;
    if (host.composite_done == VK_NULL_HANDLE || g_device_context.device == VK_NULL_HANDLE) {
        return true;
    }
    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1;
    wait_info.pSemaphores = &host.composite_done;
    wait_info.pValues = &host.composite_done_next_value;
    const VkResult waited = vkWaitSemaphores(g_device_context.device, &wait_info, 1'000'000'000ull);
    if (waited != VK_SUCCESS) {
        log_line("HOST_COMPOSITE_SHUTDOWN_WAIT VkResult=" + std::to_string(static_cast<int>(waited)));
    }
    return waited == VK_SUCCESS;
}

// The presenter's HUD-less target is written by the composite in
// Minecraft's submit (present/dxgi_presenter.h): before it is released,
// that submit must be done. True once composite_done reaches `value`, or
// when the semaphore is gone, which teardown does only after proving every
// composite done (destroy_all; a pending one abandons it instead). A blocked
// device proves nothing: its wait fails and the target is kept. Not with the
// renderer mutex held.
bool wait_host_composite_done(std::uint64_t value, std::uint64_t timeout_ns) noexcept {
    try {
        std::scoped_lock lock(g_mutex);
        const VkSemaphore semaphore = g_present_context.host.composite_done;
        if (semaphore == VK_NULL_HANDLE || g_device_context.device == VK_NULL_HANDLE) {
            return true;
        }
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &semaphore;
        wait.pValues = &value;
        return vkWaitSemaphores(g_device_context.device, &wait, timeout_ns) == VK_SUCCESS;
    } catch (...) {
        return false;
    }
}

void destroy_host_composite_semaphore() {
    renderer::present::HostCompositeState& host = g_present_context.host;
    if (host.composite_done != VK_NULL_HANDLE && g_device_context.device != VK_NULL_HANDLE) {
        vkDestroySemaphore(g_device_context.device, host.composite_done, nullptr);
    }
    host = {};
}

void create_frame_objects() {
    ensure_command_pool();
    renderer::present::create_frame_submit_context(g_frame_submit_context, g_device_context.device);
    destroy_world_rt_tlas_slots();
    g_world_rt_tlas_slots.resize(g_frame_submit_context.frame_slots.size());
    g_world_rt_tlas_bindings.resize(g_frame_submit_context.frame_slots.size());
    g_world_rt_lighting_bindings.resize(g_frame_submit_context.frame_slots.size());
    renderer::frame::configure_world_rt_entity_slots(
        world_rt_tlas_device(), g_frame_submit_context.frame_slots.size());
    renderer::frame::configure_world_rt_particle_slots(
        world_rt_tlas_device(), g_frame_submit_context.frame_slots.size());
    {
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        renderer::frame::create_world_rt_clouds(runtime, g_world_rt_clouds, g_world_rt_cloud_generation);
        renderer::frame::configure_world_rt_weather_slots(runtime, g_frame_submit_context.frame_slots.size());
    }
    {
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        renderer::frame::create_world_rt_lights_pass(
            runtime,
            g_world_rt_lights_pass,
            g_frame_submit_context.frame_slots.size());
        renderer::frame::create_world_rt_exposure(
            runtime,
            g_world_rt_exposure,
            g_frame_submit_context.frame_slots.size());
        renderer::frame::create_world_rt_present_pass(
            runtime,
            g_world_rt_present_pass,
            g_frame_submit_context.frame_slots.size());
        renderer::frame::create_world_rt_reference(
            runtime,
            g_world_rt_reference,
            g_frame_submit_context.frame_slots.size());
        renderer::frame::create_world_rt_sky_tables(runtime, g_world_rt_sky_tables);
        renderer::frame::create_world_rt_bolt_pass(
            runtime, g_world_rt_bolt, g_frame_submit_context.frame_slots.size());
    }
    destroy_world_rt_section_tables();
    g_world_rt_section_tables.resize(g_frame_submit_context.frame_slots.size());
    if (g_device_context.gpu_timestamps_available) {
        renderer::frame::create_frame_gpu_timestamps(
            g_frame_gpu_timestamps,
            g_device_context.device,
            g_frame_submit_context.frame_slots.size(),
            g_device_context.gpu_timestamp_period_ns,
            g_device_context.queue_timestamp_valid_bits);
    }
}

using BufferResource = renderer::device::BufferResource;
using ImageResource = renderer::device::ImageResource;
using AccelBuildMetrics = renderer::device::AccelerationBuildMetrics;
using GpuTimingAccum = renderer::device::GpuTimingAccum;
using GpuTimestampScope = renderer::device::GpuTimestampScope;

using WorldRtPushConstants = renderer::frame::WorldRtPushConstants;
using WorldRtCameraConfig = renderer::frame::WorldRtCameraConfig;
using WorldRtCameraHistoryGpuData = renderer::frame::WorldRtCameraHistoryGpuData;

WorldRtCameraConfig previous_present_camera_config() {
    WorldRtCameraConfig camera{};
    camera.mode = g_previous_present_camera.available ? "render-frame-minecraft" : "blocked";
    camera.position[0] = g_previous_present_camera.x;
    camera.position[1] = g_previous_present_camera.y;
    camera.position[2] = g_previous_present_camera.z;
    camera.axes = g_previous_present_camera.axes;
    camera.fov_degrees = g_previous_present_camera.fov_degrees;
    camera.aspect_ratio = g_previous_present_camera.aspect_ratio;
    return camera;
}

// PG §3.7, RR §3.6: a frame jitters only while Ray Reconstruction runs on
// it, from its render extent to the host ring's, through as many positions
// as Spectra's setting asks.
std::uint32_t present_trace_jitter_phases(const VkExtent2D render_extent) {
    const VkExtent2D output = present_trace_output_extent();
    return renderer::ngx::rr_active(output)
        ? renderer::frame::world_rt_jitter_phases(render_extent.width, render_extent.height, output.width,
            output.height, g_renderer_settings.rr_jitter_multiple)
        : 0;
}

// The steps Minecraft's animated block textures have taken this frame, from
// its frame facts; 0, the first frame of every animation, without them.
std::uint32_t frame_texture_ticks() {
    const R2MinecraftFrameFacts* const facts = g_minecraft_frame_pose_facts.facts();
    if (facts == nullptr || (facts->providedFactsMask & R2_MC_FRAME_FACT_TEXTURE_TICKS) == 0) {
        return 0;
    }
    return static_cast<std::uint32_t>(facts->textureTicks);
}

// G6's media for the path tracer: the water's optical classes
// (material/water_optics.h), computed once; the camera's water colour stays
// the default ocean's until the frame facts carry the camera's biome.
const renderer::frame::WorldRtVisualsGpuData& world_rt_visuals_gpu_data() {
    static const renderer::frame::WorldRtVisualsGpuData data = [] {
        renderer::frame::WorldRtVisualsGpuData result{};
        const auto& classes = renderer::material::water_optical_classes();
        static_assert(renderer::material::kWaterOpticalClassCount <= renderer::frame::kWorldRtWaterClassSlots);
        result.info[1] = static_cast<std::int32_t>(classes.size());
        for (std::size_t index = 0; index < classes.size(); ++index) {
            renderer::frame::WorldRtWaterClassGpuData& gpu = result.water_classes[index];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                gpu.anchor[channel] = classes[index].anchor[channel];
                gpu.absorption[channel] = classes[index].absorption[channel];
                gpu.scattering[channel] = classes[index].scattering[channel];
            }
            gpu.absorption[3] = classes[index].asymmetry;
        }
        for (std::size_t channel = 0; channel < 3; ++channel) {
            result.camera_water_colour[channel] = classes[0].anchor[channel];
        }
        return result;
    }();
    return data;
}

// The frame's wind and rain over the water, the weather's clock, and the waves
// it makes (frame/water_waves.h) about the camera: the same for every reader in
// the frame, the field (rtxpt/water_wave_field.h), the shading and the water's
// surface mesh; and the frame's step, which the gusts drift by. The wave height
// of the settings applies to Ultra water, whose surface moves; High keeps the
// default's.
struct FrameWaves {
    renderer::frame::WaterWaves waves;
    float wind = 0.0f;
    float heading = 0.0f;
    float rain = 0.0f;
    float step = 0.0f;
};

FrameWaves frame_waves() {
    const renderer::frame::WorldRtSurfaceWind wind = renderer::frame::world_rt_surface_wind();
    const renderer::rtxpt::RtxptSettings& settings = g_renderer_settings.rtxpt;
    const float height = settings.water_quality == renderer::rtxpt::RtxptWaterQuality::ultra ? settings.water_wave_height : 1.0f;
    FrameWaves out;
    out.waves = renderer::frame::make_water_waves(wind.seconds, wind.speed, wind.swell_heading, height, g_present_camera_x,
        g_present_camera_z);
    out.wind = wind.speed;
    out.heading = wind.swell_heading;
    out.rain = wind.rain;
    out.step = static_cast<float>(g_present_context.present_delta_seconds);
    return out;
}

renderer::frame::WorldRtFrameConstantsFrameInput present_trace_frame_constants_input(
    renderer::frame::WorldRtTemporalFrameState* temporal,
    const renderer::frame::WorldRtFrameBounds& frame_bounds,
    uint32_t width,
    uint32_t height,
    std::int32_t material_image_count,
    std::int32_t albedo_image_count,
    const renderer::frame::WorldRtTemporalHistoryKey& history_key,
    std::uint32_t texture_ticks,
    std::int32_t scene_quad_count,
    std::int32_t instance_base_count) {
    renderer::frame::WorldRtFrameConstantsFrameInput input{};
    input.temporal = temporal;
    input.bounds = frame_bounds;
    input.current_camera.render_frame_camera_available =
        g_render_frame_camera_available;
    input.current_camera.camera_source = g_present_camera_source;
    input.current_camera.position[0] = g_present_camera_x;
    input.current_camera.position[1] = g_present_camera_y;
    input.current_camera.position[2] = g_present_camera_z;
    input.current_camera.axes = g_present_camera_axes;
    input.current_camera.fov_degrees = g_present_camera_fov_degrees;
    input.current_camera.aspect_ratio = g_present_camera_aspect_ratio;
    input.previous_camera = previous_present_camera_config();
    input.minecraft =
        renderer::frame::build_world_rt_minecraft_frame_facts_input(g_minecraft_frame_pose_facts.facts());
    // The camera's hands of this frame's entity packet, where their lights stand.
    input.hands = renderer::frame::world_rt_entity_hands();
    // The End's sky of the active packs.
    prepare_end_sky();
    input.sky_model.end_sky_address = g_end_sky_address;
    if (g_prague_sky != nullptr) {
        input.sky_model.address = g_prague_sky->address;
        input.sky_model.tables_address = g_prague_sky->tables_address;
        input.sky_model.constants_offset =
            static_cast<std::uint32_t>(renderer::sky::prague_sky_constants_offset(g_prague_sky->layout));
        input.sky_model.layout = &g_prague_sky->layout;
        input.sky_model.stars_address = g_prague_sky->stars_address;
        input.sky_model.star_vectors_address = g_prague_sky->star_vectors_address;
        input.sky_model.moon_map_address = g_prague_sky->moon_map_address;
        // The stars as PsychoVisual's eye sees them against their own sky:
        // its night/day law and the exposure the frames last applied.
        const renderer::frame::WorldRtExposureSettings& camera = g_renderer_settings.exposure;
        const renderer::frame::WorldRtEyeSettings& eye = g_renderer_settings.eye;
        if (g_present_context.composite_controls.source[3] != 0.0f
            && camera.mode == renderer::frame::WorldRtExposureMode::automatic && camera.key > 0.0f
            && eye.reference_white > 0.0f && g_world_rt_exposure.has_latest
            && g_world_rt_exposure.latest.exposure > 0.0f) {
            input.sky_model.star_sight.key_over_exposure = camera.key / g_world_rt_exposure.latest.exposure;
            input.sky_model.star_sight.law_slope = eye.brightness_slope;
            input.sky_model.star_sight.law_reference_log2 = std::log2(camera.key * eye.reference_white);
            input.sky_model.star_sight.law_floor_ev = eye.floor_ev;
        }
    }
    input.sky_settings = g_renderer_settings.sky;
    input.sky_settings.vanilla_weather = false;
    input.emitter_groups = g_renderer_settings.emitter_group_colours;
    input.camera_lights = g_renderer_settings.camera_lights;
    input.visual_settings = g_renderer_settings.visuals;
    // At High cloud quality the overlay lays a quarter of the clouds through
    // the clouds' view, which holds the last frame's where a submitted frame
    // left them at this render size.
    input.visual_settings.cloud_quality = !cloud_view_quarter(width, height) ? 0
        : g_world_rt_clouds.view_width == width && g_world_rt_clouds.view_height == height ? 2 : 1;
    input.cloud_weather = renderer::frame::world_rt_cloud_weather();
    input.visuals = world_rt_visuals_gpu_data();
    input.visuals.weather = renderer::frame::world_rt_weather_gpu_data();
    const renderer::frame::WorldRtLightningFrame lightning = renderer::frame::world_rt_lightning_frame();
    std::copy(std::begin(lightning.sky), std::end(lightning.sky), std::begin(input.lightning_sky));
    input.width = width;
    input.height = height;
    input.present_delta_seconds = g_present_context.present_delta_seconds;
    input.frame_index = g_frame_index;
    input.current_camera_frame_id = g_present_camera_frame_id;
    input.previous_camera_frame_id = g_previous_present_camera.frame_id;
    input.material_image_count = material_image_count;
    input.albedo_image_count = albedo_image_count;
    input.texture_ticks = texture_ticks;
    input.scene_quad_count = scene_quad_count;
    input.instance_base_count = instance_base_count;
    input.history_key = history_key;
    input.previous_camera_available = g_previous_present_camera.available;
    input.present_timing_available = g_present_context.timing_available;
    input.jitter_phases = present_trace_jitter_phases(VkExtent2D{width, height});
    const VkExtent2D output = present_trace_output_extent();
    const auto& settings = g_renderer_settings.rtxpt;
    input.texture_lod_bias = renderer::frame::world_rt_texture_lod_bias(width,
        renderer::ngx::rr_active(output) ? output.width : 0, settings.auto_texture_bias, settings.texture_epsilon);
    return input;
}

// Section-table rows the frame's instances index: at most 2^24.
std::int32_t selection_instance_base_count(
    const renderer::frame::WorldRtSceneSelection& selection) {
    return static_cast<std::int32_t>(selection.row_count());
}

// What a frame traces, for its constants: the selection and, when the frame
// traces them, its entities and particles.
struct TraceSceneExtent {
    renderer::frame::WorldRtFrameBounds bounds{};
    int quad_count = 0;
    std::int32_t instance_base_count = 0;
};

void add_frame_quads(
    TraceSceneExtent& extent,
    bool& any,
    const renderer::frame::WorldRtFrameBounds& added,
    const std::uint32_t quads) {
    if (quads == 0) {
        return;
    }
    if (!any) {
        extent.bounds = added;
        any = true;
    } else {
        extent.bounds.min_x = std::min(extent.bounds.min_x, added.min_x);
        extent.bounds.min_y = std::min(extent.bounds.min_y, added.min_y);
        extent.bounds.min_z = std::min(extent.bounds.min_z, added.min_z);
        extent.bounds.max_x = std::max(extent.bounds.max_x, added.max_x);
        extent.bounds.max_y = std::max(extent.bounds.max_y, added.max_y);
        extent.bounds.max_z = std::max(extent.bounds.max_z, added.max_z);
    }
    extent.quad_count += static_cast<int>(quads);
    // The frame's own rows end with the particle sheets'.
    extent.instance_base_count = std::max(
        extent.instance_base_count,
        static_cast<std::int32_t>(renderer::scene::kParticleSheetCustomIndex + 1u));
}

TraceSceneExtent trace_scene_extent(
    const renderer::frame::WorldRtSceneSelection& selection,
    const renderer::frame::WorldRtEntityFrame* entities,
    const renderer::frame::WorldRtParticleFrame* particles) {
    TraceSceneExtent extent{
        selection.bounds(),
        selection.quad_count(),
        selection_instance_base_count(selection)};
    bool any = selection.instance_count() > 0;
    if (entities != nullptr) {
        add_frame_quads(extent, any, entities->bounds, entities->quad_count);
    }
    if (particles != nullptr) {
        add_frame_quads(extent, any, particles->bounds, particles->quad_count);
    }
    return extent;
}

// A slot's binding snapshot, rewritten in place when no earlier frame still
// holds it.
template <typename Snapshot>
std::shared_ptr<Snapshot> reusable_binding_snapshot(std::shared_ptr<Snapshot>& held) {
    if (held == nullptr || held.use_count() != 1) {
        held = std::make_shared<Snapshot>();
    } else {
        *held = Snapshot{};
    }
    return held;
}

// The light across the view changed at once, and RR's history would fade the
// old light out over frames. Under preset F the next k_rr_responsive_frames
// frames Ray Reconstruction takes carry its responsivity mask at +1 over the
// whole view (RR §3.4.14: positive values make the output follow changes in its
// input), so RR takes the new light at once and keeps its history. The mask is
// filled when a frame's resources are first used and only read after that
// (record_rtxpt_frame), so a change costs no GPU command of the renderer's. A
// change during those frames starts the count over. False, and nothing done,
// where the model takes no mask. An event belongs here when it changes the
// light across the view between two frames and starts no new history epoch.
// The mask covers the whole view and trades stability for response while it
// lasts, so a change to a part of the view, a torch placed or a lamp switched,
// is left to RR (RR §3.4.14: for input "the model cannot otherwise deal
// with").
bool rr_respond(const char* reason) {
    if (!renderer::ngx::rr_takes_responsivity()) {
        return false;
    }
    if (g_rr_responsive_frames == 0) {
        log_line(std::string("NATIVE_RENDERER_RR_RESPOND reason=") + reason
            + " frames=" + std::to_string(k_rr_responsive_frames));
    }
    g_rr_responsive_frames = k_rr_responsive_frames;
    return true;
}

// A new history epoch: every store of earlier light holds light the scene no
// longer has, and starts over. Ray Reconstruction's history follows it through
// the temporal history key, the exposure through its reset sequence, SHaRC's
// cache and NEE-AT's feedback through RtxptFrameInput::history_epoch.
void start_history_epoch(const std::string& reason) {
    ++g_history_epoch;
    log_line("NATIVE_RENDERER_HISTORY_RESET reason=" + reason);
}

// A frame whose overworld clock stepped more than
// k_history_day_time_jump_ticks, either way, from the last frame that read
// it starts a new history epoch: every accumulated history holds the light
// of the old time. A shorter step of k_rr_respond_day_time_ticks or more moves
// the sun and moon at once, and RR follows it (rr_respond).
void note_day_time_jump() {
    const R2MinecraftFrameFacts* const facts = g_minecraft_frame_pose_facts.facts();
    if (facts == nullptr || (facts->providedFactsMask & R2_MC_FRAME_FACT_DAY_TIME) == 0) {
        return;
    }
    const std::uint64_t day_time = facts->dayTime;
    const std::uint64_t step = day_time > g_history_day_time
        ? day_time - g_history_day_time
        : g_history_day_time - day_time;
    if (g_history_day_time_known && step > k_history_day_time_jump_ticks) {
        ++g_eye_epoch;
        start_history_epoch("day-time-jump from=" + std::to_string(g_history_day_time) + " to=" + std::to_string(day_time));
    } else if (g_history_day_time_known && step >= k_rr_respond_day_time_ticks) {
        rr_respond("day-time-step");
    }
    g_history_day_time = day_time;
    g_history_day_time_known = true;
}

// The camera moving further between two frames than any flight takes it (a
// teleport, a respawn, an ender pearl) starts a new history epoch: what the
// frames before saw is another place. The eye keeps its adaptation, as a
// portal's does.
constexpr float k_history_camera_jump_m = 32.0f;
float g_history_camera[3]{};
bool g_history_camera_known = false;

void note_camera_jump() {
    if (!g_render_frame_camera_available) {
        return;
    }
    const float dx = g_present_camera_x - g_history_camera[0];
    const float dy = g_present_camera_y - g_history_camera[1];
    const float dz = g_present_camera_z - g_history_camera[2];
    if (g_history_camera_known && dx * dx + dy * dy + dz * dz > k_history_camera_jump_m * k_history_camera_jump_m) {
        start_history_epoch("camera-jump metres=" + std::to_string(std::sqrt(dx * dx + dy * dy + dz * dz)));
    }
    g_history_camera[0] = g_present_camera_x;
    g_history_camera[1] = g_present_camera_y;
    g_history_camera[2] = g_present_camera_z;
    g_history_camera_known = true;
}

// The time PsychoVisual's eye adapts over this frame (audit E §5), since the
// last frame whose eye was submitted, so a frame that is not submitted
// passes its time on:
// - the game's own, ticks and the partial tick, which stops while a
//   singleplayer game is paused and keeps a stall's time (the server's time
//   sync brings the client's clock up); never more than the wall time, since
//   a level's clock replaced or set forward is not time that passed;
// - without the game time, the wall time;
// - none while a screen is open: adaptation is frozen in menus, and the time
//   behind them is not made up afterwards;
// - at most a minute.
float eye_frame_seconds(const std::chrono::steady_clock::time_point now) {
    const R2MinecraftFrameFacts* const facts = g_minecraft_frame_pose_facts.facts();
    EyeClock reading;
    reading.wall = now;
    reading.wall_known = true;
    const double wall = g_eye_clock.wall_known ? std::chrono::duration<double>(now - g_eye_clock.wall).count() : 0.0;
    double elapsed = wall;
    if (facts != nullptr && (facts->providedFactsMask & R2_MC_FRAME_FACT_GAME_TIME) != 0) {
        reading.game_seconds =
            (static_cast<double>(facts->gameTime) + static_cast<double>(facts->partialTick)) / 20.0;
        reading.game_known = true;
        elapsed = g_eye_clock.game_known
            ? std::min(std::max(reading.game_seconds - g_eye_clock.game_seconds, 0.0), wall + 0.05)
            : 0.0;
    }
    const bool menu = facts != nullptr && (facts->providedFactsMask & R2_MC_FRAME_FACT_UI_COMPOSITION_STATE) != 0
        && (facts->uiCompositionFlags & R2_MC_UI_COMPOSITION_SCREEN) != 0;
    g_eye_clock_reading = reading;
    g_eye_clock_reading_taken = true;
    return menu ? 0.0f : static_cast<float>(std::clamp(elapsed, 0.0, 60.0));
}

// The temporal history resets with a new history epoch and on a new render
// extent. A section publication moves no camera, so the history spans it:
// the key's scene generation stays 0.
renderer::frame::WorldRtTemporalHistoryKey present_trace_history_key(
    uint32_t width,
    uint32_t height) {
    return renderer::frame::make_world_rt_temporal_history_key(
        g_history_epoch,
        0,
        width,
        height);
}

renderer::frame::WorldRtPreparedFrameConstantsFrame prepare_present_trace_frame_constants(
    const renderer::frame::WorldRtSceneSelection& selection,
    const renderer::frame::WorldRtEntityFrame& entities,
    const renderer::frame::WorldRtParticleFrame& particles,
    uint32_t width,
    uint32_t height) {
    const renderer::frame::WorldRtTemporalHistoryKey history_key =
        present_trace_history_key(width, height);
    const TraceSceneExtent extent = trace_scene_extent(selection, &entities, &particles);
    return renderer::frame::prepare_world_rt_frame_constants_pre_acquire(
        present_trace_frame_constants_input(
            &g_world_rt_temporal_frame_state,
            extent.bounds,
            width,
            height,
            0,
            0,
            history_key,
            frame_texture_ticks(),
            extent.quad_count,
            extent.instance_base_count),
        selection.revision(),
        extent.quad_count,
        history_key,
        extent.instance_base_count);
}

void gpu_runtime_mark_device_blocked(void*, const std::string& message) {
    const std::scoped_lock terminal_lock(g_device_terminal_mutex);
    g_chunk_publication_worker_gate.report_failure(
        message.empty() ? "gpu-runtime-device-blocked" : message);
    g_native_device_blocked_for_workers.store(true, std::memory_order_release);
}

void gpu_runtime_log_line(void*, const std::string& message) {
    log_line(message);
}

bool scene_residency_terminal_blocked(void*) {
    return g_native_device_blocked_for_workers.load(std::memory_order_acquire);
}

renderer::device::GpuRuntimeContext gpu_runtime_context() {
    require_native_device_not_blocked("gpuRuntimeContext");
    renderer::device::GpuRuntimeContext runtime = renderer::device::gpu_runtime_context(
        g_device_context,
        k_one_time_command_wait_timeout_ns,
        gpu_runtime_mark_device_blocked,
        gpu_runtime_log_line);
    runtime.queue_submit_mutex = &g_vulkan_queue_mutex;
    runtime.terminal_blocked = scene_residency_terminal_blocked;
    return runtime;
}

// Once a second while sections move toward the scene, where they wait:
// TERRAIN_PIPE with what the palette ready queue, the residency worker
// (pending, building, built) and the publication worker hold now, and since
// the last line the batches and sections the residency worker submitted,
// the microseconds it spent preparing them (split into their textures'
// uploads, payloads, own buffers, arena and submission) and waiting with nothing
// pending, with its ready queue full and with every build slot or its cost
// taken, the sections it finished and the stale ones it dropped, and the
// publication worker's passes, microseconds publishing, waiting while work
// was left and idle, and the passes the scene lock turned away.
struct TerrainPipelineSample {
    renderer::scene_async::SceneResidencyCounts residency{};
    renderer::scene_async::SceneResidencyProxyBatchPrepMicros prep{};
    renderer::scene_async::ChunkPublicationWorkerCounts publication{};
    std::uint64_t palette_capacity_waits = 0;
};
std::chrono::steady_clock::time_point g_terrain_pipeline_logged_at{};
TerrainPipelineSample g_terrain_pipeline_logged{};

std::uint64_t g_read_columns_checked = 0;

void log_terrain_pipeline_if_due() {
    const auto now = std::chrono::steady_clock::now();
    if (now - g_terrain_pipeline_logged_at < std::chrono::seconds(1)) {
        return;
    }
    g_terrain_pipeline_logged_at = now;
    const renderer::scene::TerrainStoreCounts store = g_terrain_store.counts();
    if (store.read_columns_confirmed + store.read_columns_corrected != g_read_columns_checked) {
        g_read_columns_checked = store.read_columns_confirmed + store.read_columns_corrected;
        log_line("NATIVE_RENDERER_REGION_READ_CHECK confirmed=" + std::to_string(store.read_columns_confirmed)
            + " corrected=" + std::to_string(store.read_columns_corrected)
            + " sections=" + std::to_string(store.read_sections_corrected));
    }
    TerrainPipelineSample sample{};
    sample.residency = g_scene_residency_lane.counts();
    sample.prep = renderer::scene_async::scene_residency_proxy_batch_prep_micros();
    sample.publication = g_chunk_publication_worker.counts();
    const renderer::scene_async::SectionPaletteReadyQueueSnapshot palette =
        g_section_palette_admission_lane.ready_snapshot();
    sample.palette_capacity_waits = palette.capacity_wait_count;
    const TerrainPipelineSample last = std::exchange(g_terrain_pipeline_logged, sample);
    const auto since = [](const std::uint64_t now_value, const std::uint64_t then_value) {
        return std::to_string(now_value >= then_value ? now_value - then_value : now_value);
    };
    const renderer::scene_async::SceneResidencyCounts& r = sample.residency;
    const renderer::scene_async::ChunkPublicationWorkerCounts& p = sample.publication;
    if (r.batch_count == last.residency.batch_count
        && p.publish_cycle_count == last.publication.publish_cycle_count
        && r.pending_count == 0 && r.in_flight_count == 0 && r.ready_count == 0
        && palette.ready_count == 0) {
        return;
    }
    log_line("TERRAIN_PIPE paletteReady=" + std::to_string(palette.ready_count)
        + " paletteCapacityWaits=" + since(sample.palette_capacity_waits, last.palette_capacity_waits)
        + " pending=" + std::to_string(r.pending_count)
        + " building=" + std::to_string(r.in_flight_count)
        + " built=" + std::to_string(r.ready_count)
        + " batches=" + since(r.batch_count, last.residency.batch_count)
        + " sections=" + since(r.batch_total_slots, last.residency.batch_total_slots)
        + " prepUs=" + since(r.batch_total_micros, last.residency.batch_total_micros)
        + " prepTexturesUs=" + since(sample.prep.textures, last.prep.textures)
        + " prepPayloadsUs=" + since(sample.prep.payloads, last.prep.payloads)
        + " prepBuffersUs=" + since(sample.prep.buffers, last.prep.buffers)
        + " prepArenaUs=" + since(sample.prep.arena, last.prep.arena)
        + " prepSubmitUs=" + since(sample.prep.submit, last.prep.submit)
        + " idleUs=" + since(r.idle_wait_micros, last.residency.idle_wait_micros)
        + " builtFullUs=" + since(r.ready_wait_micros, last.residency.ready_wait_micros)
        + " slotsFullUs=" + since(r.slot_wait_micros, last.residency.slot_wait_micros)
        + " finished=" + since(r.completed_count, last.residency.completed_count)
        + " stale=" + since(r.stale_discard_count, last.residency.stale_discard_count)
        + " pubPasses=" + since(p.publish_cycle_count, last.publication.publish_cycle_count)
        + " pubUs=" + since(p.publish_micros, last.publication.publish_micros)
        + " pubWorkWaitUs=" + since(p.work_wait_micros, last.publication.work_wait_micros)
        + " pubIdleUs=" + since(p.idle_wait_micros, last.publication.idle_wait_micros)
        + " pubLockMisses=" + since(p.lock_contention_count, last.publication.lock_contention_count));
}

// Once a second: the driver's budget and the allocator's statistics set the
// section pool's byte limit, feed the VRAM counters and go to the engine log.
void refresh_gpu_memory_budget_if_due() {
    if (g_device_context.allocator == nullptr) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (g_gpu_memory_budget_last_refresh.time_since_epoch().count() != 0
        && now - g_gpu_memory_budget_last_refresh
            < k_gpu_memory_budget_refresh_interval) {
        return;
    }
    g_gpu_memory_budget_last_refresh = now;

    renderer::device::GpuAllocator& allocator = *g_device_context.allocator;
    const std::vector<renderer::device::GpuHeapBudget> heaps = allocator.heap_budgets();
    const renderer::device::DeviceLocalMemoryBudget observed =
        renderer::device::summarize_device_local_memory_budget(
            heaps,
            g_memory_budget_extension_available);
    g_device_context.memory_budget = observed;
    const std::uint64_t section_bytes =
        allocator.pool_bytes(renderer::device::GpuMemoryPool::section);
    const std::uint64_t section_limit =
        renderer::scene::section_residency_byte_limit(observed, section_bytes);
    if (section_limit != 0) {
        allocator.set_pool_byte_limit(
            renderer::device::GpuMemoryPool::section,
            section_limit);
    }
    // Sections the budget refused wait for retry progress; under the high
    // watermark the pool has room to try them again. Over it, the
    // publication worker evicts to make that room.
    if (section_limit == 0
        || section_bytes < section_limit / 100
            * renderer::scene::SectionResidencyCoveragePolicy{}.high_watermark_percent) {
        g_section_palette_admission_lane.notify_retry_progress();
    } else {
        g_section_residency_pressure_due.store(true, std::memory_order_release);
    }
    std::uint64_t allocations = 0;
    std::uint64_t blocks = 0;
    std::uint64_t block_bytes = 0;
    std::uint64_t allocation_bytes = 0;
    for (const renderer::device::GpuHeapBudget& heap : heaps) {
        allocations += heap.allocation_count;
        blocks += heap.block_count;
        block_bytes += heap.block_bytes;
        allocation_bytes += heap.allocation_bytes;
    }
    log_line(
        "GPU_MEMORY allocations=" + std::to_string(allocations)
        + " blocks=" + std::to_string(blocks)
        + " blockBytes=" + std::to_string(block_bytes)
        + " allocationBytes=" + std::to_string(allocation_bytes)
        + " sectionBytes=" + std::to_string(section_bytes)
        + " sectionLimitBytes=" + std::to_string(section_limit)
        + " deviceLocalUsageBytes=" + std::to_string(observed.device_local_usage_bytes)
        + " deviceLocalBudgetBytes=" + std::to_string(observed.device_local_budget_bytes)
        + " staleLightTreeFrames=" + std::to_string(g_world_rt_lights_pass.stale_frames)
        + " referenceAllocationFailures=" + std::to_string(g_world_rt_reference.allocation_failures));
}

// After every renderer resource is destroyed. An allocation still live means
// its owner leaked it: the allocator then keeps its memory rather than free
// it under a live object.
void destroy_gpu_allocator() {
    // On a clean end the GPU has written every marker but the last frame's.
    log_line("GPU_MARKERS_AT_END " + renderer::device::describe_gpu_markers());
    renderer::device::stop_gpu_markers();
    if (g_gpu_allocator != nullptr && g_gpu_marker_buffer.buffer != VK_NULL_HANDLE) {
        g_gpu_allocator->destroy_buffer(g_gpu_marker_buffer.buffer, g_gpu_marker_buffer.memory);
    }
    g_gpu_marker_buffer = {};
    if (g_gpu_allocator == nullptr) {
        g_device_context.allocator = nullptr;
        return;
    }
    std::uint64_t live_allocations = 0;
    for (const renderer::device::GpuHeapBudget& heap : g_gpu_allocator->heap_budgets()) {
        live_allocations += heap.allocation_count;
    }
    if (live_allocations == 0) {
        delete g_gpu_allocator;
    } else {
        log_line(
            "GPU_ALLOCATOR_KEPT_AT_SHUTDOWN liveAllocations="
            + std::to_string(live_allocations));
    }
    g_gpu_allocator = nullptr;
    g_device_context.allocator = nullptr;
}

renderer::frame::WorldRtPipelineBackendContext world_rt_pipeline_backend_context(
    renderer::device::GpuRuntimeContext& runtime) {
    renderer::frame::WorldRtPipelineBackendContext context{};
    context.device = g_device_context.device;
    context.rt_pipeline_properties = g_device_context.rt_pipeline_properties;
    context.create_ray_tracing_pipelines = g_vkCreateRayTracingPipelinesKHR;
    context.get_ray_tracing_shader_group_handles = g_vkGetRayTracingShaderGroupHandlesKHR;
    context.get_ray_tracing_shader_group_stack_size = g_vkGetRayTracingShaderGroupStackSizeKHR;
    context.gpu_runtime = &runtime;
    context.material_features = g_material_features.load(std::memory_order_relaxed);
    context.opacity_micromap = renderer::device::shared_device_record().opacity_micromap;
    context.reorder_paths = true;
    context.shader_directory = g_shader_directory;
    context.texture_set_layout =
        g_texture_uploads != nullptr ? g_texture_uploads->heap().layout() : VK_NULL_HANDLE;
    return context;
}

// The ray tracing pipeline's build time: the driver compiles it on the
// render thread, and it is most of a first boot's wait.
void log_world_rt_pipeline_build() {
    log_line("WORLD_RT_PIPELINE " + g_world_rt_pipeline_cache.pipeline_last_action
        + " ms=" + std::to_string(g_world_rt_pipeline_cache.pipeline_build_millis)
        + " material=" + std::to_string(g_world_rt_pipeline_cache.material_features)
        + g_world_rt_pipeline_cache.pipeline_stack_sizes
        + (g_world_rt_pipeline_cache.shader_directory.empty()
            ? std::string()
            : " shaders=" + g_world_rt_pipeline_cache.shader_directory.string()));
}

// The texture pages' heap and upload queue (texture/texture_store.h). The
// pages filter with the device's anisotropy, up to 16 samples; ray cones pick
// the footprint (shaders/world_rt_textures.glsl). Without them no pipeline
// can be made and the world is not traced, logged.
void create_texture_uploads() {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(g_device_context.physical_device, &properties);
    const float anisotropy = renderer::device::shared_device_record().sampler_anisotropy
        ? std::min(16.0f, properties.limits.maxSamplerAnisotropy)
        : 1.0f;
    auto uploads = std::make_unique<renderer::texture::TextureUploads>();
    // On the build queue (device/device_context.h): textures load and upload
    // on worker threads.
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    runtime.queue = g_device_context.build_queue;
    if (!uploads->create(runtime, anisotropy)) {
        log_line("TEXTURE_UPLOADS_UNAVAILABLE");
        return;
    }
    g_texture_uploads = std::move(uploads);
}

// The shared device's ray tracing functions, which RTXPT's pipelines are
// made with.
renderer::rtxpt::RtxptPipelineFunctions rtxpt_pipeline_functions() {
    renderer::rtxpt::RtxptPipelineFunctions functions{};
    functions.create_ray_tracing_pipelines = g_vkCreateRayTracingPipelinesKHR;
    functions.get_ray_tracing_shader_group_handles = g_vkGetRayTracingShaderGroupHandlesKHR;
    functions.cmd_trace_rays = g_vkCmdTraceRaysKHR;
    functions.properties = g_device_context.rt_pipeline_properties;
    functions.opacity_micromap = renderer::device::shared_device_record().opacity_micromap;
    functions.capture_statistics = renderer::device::shared_device_record().pipeline_statistics;
    return functions;
}

renderer::rtxpt::RtxptMode rtxpt_mode_wanted() {
    return g_renderer_settings.path_tracer == renderer::seam::PathTracer::rtxpt_reference
        ? renderer::rtxpt::RtxptMode::reference
        : renderer::rtxpt::RtxptMode::realtime;
}

// RTXPT's pipelines in the mode the settings ask for, compiled on a thread
// of their own from the renderer's start, for the first RTXPT frame to take
// (create_rtxpt_frame): cold, after a new driver or new shaders, the driver
// takes up to a minute over them, which that frame would stall the game
// for. A world's load waits for them under its screen (worldLoadingFrame),
// and frames are skipped until they are done.
struct RtxptPrecompile {
    renderer::rtxpt::RtxptMode mode = renderer::rtxpt::RtxptMode::realtime;
    std::thread thread;
    std::atomic<bool> done{false};
    renderer::rtxpt::RtxptPipelines pipelines;
    std::string error;
    bool device_lost = false;
    std::uint64_t micros = 0;
};
std::unique_ptr<RtxptPrecompile> g_rtxpt_precompile;

void start_rtxpt_precompile() {
    if (g_rtxpt_precompile != nullptr || !g_rtxpt_device.device || g_texture_uploads == nullptr
        || g_vkCreateRayTracingPipelinesKHR == nullptr) {
        return;
    }
    std::unique_ptr<RtxptPrecompile> precompile(new (std::nothrow) RtxptPrecompile{});
    if (precompile == nullptr) {
        return;
    }
    precompile->mode = rtxpt_mode_wanted();
    RtxptPrecompile* const target = precompile.get();
    const VkDevice device = g_device_context.device;
    const renderer::rtxpt::RtxptPipelineFunctions functions = rtxpt_pipeline_functions();
    const VkDescriptorSetLayout texture_layout = g_texture_uploads->heap().layout();
    try {
        target->thread = std::thread([target, device, functions, texture_layout] {
            const auto started = std::chrono::steady_clock::now();
            try {
                if (!target->pipelines.compile(device, functions, texture_layout, target->mode, target->error)
                    && target->error.empty()) {
                    target->error = "failed";
                }
            } catch (const renderer::device::VulkanDeviceLostError& error) {
                target->error = error.what();
                target->device_lost = true;
            } catch (const std::exception& error) {
                target->error = error.what();
            } catch (...) {
                target->error = "failed";
            }
            target->micros = elapsed_micros(started);
            target->done.store(true, std::memory_order_release);
        });
    } catch (...) {
        // No thread: the first RTXPT frame compiles them itself.
        return;
    }
    g_rtxpt_precompile = std::move(precompile);
}

bool rtxpt_precompiling() {
    return g_rtxpt_precompile != nullptr && !g_rtxpt_precompile->done.load(std::memory_order_acquire);
}

// After the device is idle: joined, with what no frame took destroyed.
void drop_rtxpt_precompile() noexcept {
    if (g_rtxpt_precompile == nullptr) {
        return;
    }
    if (g_rtxpt_precompile->thread.joinable()) {
        g_rtxpt_precompile->thread.join();
    }
    g_rtxpt_precompile.reset();
}

// A lost or uncommitted device's teardown: joined, its pipelines left to it.
void abandon_rtxpt_precompile() noexcept {
    if (g_rtxpt_precompile == nullptr) {
        return;
    }
    if (g_rtxpt_precompile->thread.joinable()) {
        g_rtxpt_precompile->thread.join();
    }
    g_rtxpt_precompile->pipelines.abandon();
    g_rtxpt_precompile.reset();
}

// RTXPT's path tracer in the frame, in `mode` (rtxpt/rtxpt_frame.h), with
// the pipelines compiled from the start where they are this mode's. Without
// NVRHI's device, the texture store or its pipelines the GLSL trace goes
// on, and the log says why.
void create_rtxpt_frame(const renderer::rtxpt::RtxptMode mode) {
    g_rtxpt_trace = false;
    g_rtxpt_mode = mode;
    if (!g_rtxpt_device.device || g_texture_uploads == nullptr) {
        log_line(std::string("RTXPT_FRAME state=absent reason=")
            + (!g_rtxpt_device.device ? "nvrhi-device" : "texture-store"));
        return;
    }
    if (g_rtxpt_precompile != nullptr && g_rtxpt_precompile->thread.joinable()) {
        g_rtxpt_precompile->thread.join();
    }
    const std::unique_ptr<RtxptPrecompile> precompile = std::move(g_rtxpt_precompile);
    if (precompile != nullptr) {
        if (precompile->device_lost) {
            throw renderer::device::VulkanDeviceLostError(precompile->error);
        }
        log_line(precompile->error.empty()
            ? "RTXPT_PRECOMPILE state=done compileUs=" + std::to_string(precompile->micros)
            : "RTXPT_PRECOMPILE state=failed reason=" + precompile->error);
    }
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    std::string error;
    auto started = std::chrono::steady_clock::now();
    g_rtxpt_trace = g_rtxpt_frame.create(*g_rtxpt_device.device, runtime, rtxpt_pipeline_functions(),
        g_texture_uploads->heap().layout(), mode,
        static_cast<std::uint32_t>(g_frame_submit_context.frame_slots.size()),
        precompile != nullptr ? &precompile->pipelines : nullptr, error);
    for (const std::string& line : g_rtxpt_frame.take_pipeline_statistics()) {
        log_line(line);
    }
    const std::string mode_name = mode == renderer::rtxpt::RtxptMode::realtime ? "realtime" : "reference";
    log_line(g_rtxpt_trace
        ? "RTXPT_FRAME state=ready mode=" + mode_name + " createUs=" + std::to_string(elapsed_micros(started))
        : "RTXPT_FRAME state=absent mode=" + mode_name + " reason=" + error);
    if (g_rtxpt_trace) {
        // Without its field the water lies level and still; without its
        // surface it lies level, its waves in its shading. The field's
        // sampler filters with the device's anisotropy, as the textures'.
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(g_device_context.physical_device, &properties);
        const float anisotropy = renderer::device::shared_device_record().sampler_anisotropy
            ? std::min(16.0f, properties.limits.maxSamplerAnisotropy)
            : 1.0f;
        started = std::chrono::steady_clock::now();
        std::string waves_error;
        log_line(g_water_waves.create(gpu_runtime_context(), anisotropy, waves_error)
            ? "WATER_WAVES state=ready createUs=" + std::to_string(elapsed_micros(started))
            : "WATER_WAVES state=absent reason=" + waves_error);
        started = std::chrono::steady_clock::now();
        std::string water_error;
        log_line(g_water_surface.create(world_rt_tlas_device(), water_error)
            ? "WATER_SURFACE state=ready createUs=" + std::to_string(elapsed_micros(started))
            : "WATER_SURFACE state=absent reason=" + water_error);
        // Without its pipelines Ultra's relief stays the march's.
        started = std::chrono::steady_clock::now();
        std::string relief_error;
        log_line(g_relief_surface.create(world_rt_tlas_device(), g_texture_uploads->heap().layout(),
                     renderer::device::shared_device_record().opacity_micromap, relief_error)
            ? "RELIEF_SURFACE state=ready createUs=" + std::to_string(elapsed_micros(started))
            : "RELIEF_SURFACE state=absent reason=" + relief_error);
    }
}

// RTXPT in the mode the settings ask for (Spectra's Trace mode), followed
// between frames: made, or made again in another mode with the queue idle,
// as the frames in flight read its resources. Ray Reconstruction then
// starts its history afresh. Where reference mode cannot be made, real time
// is; where neither can, nothing else traces the world, and Minecraft draws
// it (beginFrame, fatal).
void follow_path_tracer_setting() {
    const renderer::seam::PathTracer wanted = g_renderer_settings.path_tracer;
    if (g_path_tracer_followed == wanted) {
        return;
    }
    g_path_tracer_followed = wanted;
    const renderer::rtxpt::RtxptMode mode = rtxpt_mode_wanted();
    if (g_rtxpt_trace && g_rtxpt_mode == mode) {
        return;
    }
    if (g_rtxpt_trace) {
        VkResult idle = VK_SUCCESS;
        {
            const std::scoped_lock queue_lock(g_vulkan_queue_mutex);
            idle = vkQueueWaitIdle(g_device_context.queue);
        }
        check(idle, "vkQueueWaitIdle path tracer switch");
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        g_rtxpt_frame.destroy(runtime);
        g_relief_surface.destroy(world_rt_tlas_device(), &g_world_rt_scene_selection);
        g_water_surface.destroy(world_rt_tlas_device());
        g_water_waves.destroy(runtime);
        g_rtxpt_trace = false;
    }
    g_rr_history_reset = true;
    create_rtxpt_frame(mode);
    if (!g_rtxpt_trace && mode == renderer::rtxpt::RtxptMode::reference) {
        create_rtxpt_frame(renderer::rtxpt::RtxptMode::realtime);
    }
}

// The pipeline a rebuild replaced (rebuild_world_rt_pipelines_to_features),
// destroyed on the frame-retire thread once the frames that used it retire.
struct RetiredWorldRtPipelines {
    VkDevice device = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline cloud_march = VK_NULL_HANDLE;
};

void release_retired_world_rt_pipelines(void* object) noexcept {
    RetiredWorldRtPipelines* retired = static_cast<RetiredWorldRtPipelines*>(object);
    vkDestroyPipeline(retired->device, retired->pipeline, nullptr);
    vkDestroyPipeline(retired->device, retired->cloud_march, nullptr);
    delete retired;
}

// The packs' material features and Bench's shaders: a pipeline built for
// them on a thread of its own (build_world_rt_replacement) while the frames
// keep tracing with the one they have, since the driver's first compile of a
// pack's new features held the frame thread for 37 s (the owner's 11-06 run,
// Patrix 32x). A frame puts it in with its shader binding table, the one it
// replaces released once the frames that used it retire. A build for
// features no longer wanted is dropped and the wanted ones built. A failed
// build keeps what the cache has and is not retried for those features.
bool g_pipeline_build_failed = false;
std::uint32_t g_material_failed_features = 0;
std::filesystem::path g_shader_failed_directory;

struct WorldRtPipelineBuild {
    std::uint32_t material = 0;
    std::filesystem::path shader_directory;
    std::thread thread;
    std::atomic<bool> done{false};
    renderer::frame::WorldRtPipelineReplacement replacement;
    std::string error;
    bool device_lost = false;
};
std::unique_ptr<WorldRtPipelineBuild> g_world_rt_pipeline_build;

void drop_world_rt_pipeline_build() noexcept {
    if (g_world_rt_pipeline_build == nullptr) {
        return;
    }
    if (g_world_rt_pipeline_build->thread.joinable()) {
        g_world_rt_pipeline_build->thread.join();
    }
    renderer::frame::destroy_world_rt_replacement(g_device_context.device, g_world_rt_pipeline_build->replacement);
    g_world_rt_pipeline_build.reset();
}

void join_shader_variant_warms() noexcept {
    for (const std::unique_ptr<ShaderVariantWarm>& warm : g_shader_variant_warms) {
        if (warm != nullptr && warm->thread.joinable()) {
            warm->thread.join();
        }
    }
    g_shader_variant_warms.clear();
}

// Joins background pipeline threads on abandoned teardown without destroying
// Vulkan handles on a lost/uncommitted device.
void abandon_world_rt_pipeline_threads() noexcept {
    if (g_world_rt_pipeline_build != nullptr) {
        if (g_world_rt_pipeline_build->thread.joinable()) {
            g_world_rt_pipeline_build->thread.join();
        }
        g_world_rt_pipeline_build.reset();
    }
    join_shader_variant_warms();
}

void note_world_rt_pipeline_failure(const WorldRtPipelineBuild& build, const std::string& error) {
    g_pipeline_build_failed = true;
    g_material_failed_features = build.material;
    g_shader_failed_directory = build.shader_directory;
    log_line("NATIVE_RENDERER_PIPELINE_FEATURES_FAILED material=" + std::to_string(build.material)
        + " error=" + error);
}

// A finished build put in. False, with nothing changed, where what the retire
// batch and queue need cannot be had (a later frame tries again): nothing may
// fail after the swap.
bool install_world_rt_pipeline_build(WorldRtPipelineBuild& build) {
    std::unique_ptr<RetiredWorldRtPipelines> released(new (std::nothrow) RetiredWorldRtPipelines{});
    renderer::frame::FrameRetireBatch batch{};
    try {
        batch.buffers.reserve(1);
        batch.external_releases.reserve(1);
    } catch (...) {
        return false;
    }
    if (released == nullptr || !g_frame_retire_thread.reserve(1)) {
        return false;
    }
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    renderer::frame::WorldRtPipelineRetired retired{};
    try {
        renderer::frame::install_world_rt_replacement(
            g_world_rt_pipeline_cache, world_rt_pipeline_backend_context(runtime), build.replacement, retired);
    } catch (const renderer::device::VulkanDeviceLostError&) {
        throw;
    } catch (const std::exception& error) {
        note_world_rt_pipeline_failure(build, error.what());
        renderer::frame::destroy_world_rt_replacement(g_device_context.device, build.replacement);
        return true;
    }
    log_world_rt_pipeline_build();
    released->device = g_device_context.device;
    released->pipeline = retired.pipeline;
    released->cloud_march = retired.cloud_march;
    batch.retire_signal_value = g_frame_submit_context.last_submitted_frame_retire_signal_value;
    batch.recycle_upload_buffers = false;
    batch.buffers.push_back(retired.shader_binding_table);
    batch.external_releases.push_back(
        renderer::frame::FrameRetireExternalRelease{&release_retired_world_rt_pipelines, released.release()});
    g_frame_retire_thread.enqueue(std::move(batch));
    return true;
}

void rebuild_world_rt_pipelines_to_features() {
    if (!renderer::frame::world_rt_pipeline_cache_ready(g_world_rt_pipeline_cache)) {
        return;
    }
    const std::uint32_t material = g_material_features.load(std::memory_order_relaxed);
    if (g_world_rt_pipeline_build != nullptr) {
        WorldRtPipelineBuild& build = *g_world_rt_pipeline_build;
        if (!build.done.load(std::memory_order_acquire)) {
            return;
        }
        if (build.thread.joinable()) {
            build.thread.join();
        }
        if (build.device_lost) {
            const std::string error = build.error;
            g_world_rt_pipeline_build.reset();
            throw renderer::device::VulkanDeviceLostError(error);
        }
        if (!build.error.empty()) {
            note_world_rt_pipeline_failure(build, build.error);
            g_world_rt_pipeline_build.reset();
        } else if (build.material == material && build.shader_directory == g_shader_directory) {
            if (install_world_rt_pipeline_build(build)) {
                g_world_rt_pipeline_build.reset();
            }
            return;
        } else {
            drop_world_rt_pipeline_build();
        }
    }
    if ((g_world_rt_pipeline_cache.material_features == material
            && g_world_rt_pipeline_cache.shader_directory == g_shader_directory)
        || (g_pipeline_build_failed && g_material_failed_features == material
            && g_shader_failed_directory == g_shader_directory)) {
        return;
    }
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    renderer::frame::WorldRtPipelineBackendContext context = world_rt_pipeline_backend_context(runtime);
    context.gpu_runtime = nullptr;
    context.material_features = material;
    std::unique_ptr<WorldRtPipelineBuild> build(new (std::nothrow) WorldRtPipelineBuild{});
    if (build == nullptr) {
        return;
    }
    build->material = material;
    build->shader_directory = g_shader_directory;
    const VkPipelineLayout layout = g_world_rt_pipeline_cache.pipeline.pipeline_layout;
    const VkPipelineLayout march_layout = g_world_rt_pipeline_cache.cloud_march.pipeline_layout;
    WorldRtPipelineBuild* const target = build.get();
    try {
        target->thread = std::thread([target, context, layout, march_layout] {
            try {
                target->replacement = renderer::frame::build_world_rt_replacement(context, layout, march_layout);
            } catch (const renderer::device::VulkanDeviceLostError& error) {
                target->error = error.what();
                target->device_lost = true;
            } catch (const std::exception& error) {
                target->error = error.what();
            } catch (...) {
            }
            if (target->replacement.pipeline == VK_NULL_HANDLE && target->error.empty()) {
                target->error = "failed";
            }
            target->done.store(true, std::memory_order_release);
        });
    } catch (...) {
        // No thread: a later frame tries again.
        return;
    }
    log_line("WORLD_RT_PIPELINE building material=" + std::to_string(material));
    g_world_rt_pipeline_build = std::move(build);
}

void prewarm_world_rt_pipeline_cache() {
    if (!g_rt_feature_ready) {
        return;
    }
    renderer::device::GpuRuntimeContext pipeline_runtime = gpu_runtime_context();
    (void)renderer::frame::ensure_world_rt_pipeline_cache(
        g_world_rt_pipeline_cache,
        world_rt_pipeline_backend_context(pipeline_runtime));
    log_world_rt_pipeline_build();
}

void prewarm_world_rt_descriptor_cache(
    renderer::frame::WorldRtDescriptorCache& descriptor_cache) {
    if (!g_rt_feature_ready) {
        return;
    }
    const renderer::frame::WorldRtPipelineFrameResult pipeline_frame =
        renderer::frame::acquire_world_rt_pipeline_cache(g_world_rt_pipeline_cache);
    renderer::frame::WorldRtDescriptorBackendContext descriptor_context{};
    descriptor_context.device = g_device_context.device;
    (void)renderer::frame::acquire_world_rt_descriptor_set(
        descriptor_context,
        descriptor_cache,
        pipeline_frame.descriptor_set_layout);
}

renderer::frame::WorldRtDescriptorBackendContext world_rt_descriptor_backend_context() {
    renderer::frame::WorldRtDescriptorBackendContext context{};
    context.device = g_device_context.device;
    return context;
}

void upload_host_visible(const BufferResource& buffer, const void* data, VkDeviceSize size) {
    renderer::device::GpuRuntimeContext context = gpu_runtime_context();
    renderer::device::upload_host_visible(context, buffer, data, size);
}

std::uint64_t completed_frame_retire_timeline_value() {
    if (g_device_context.device == VK_NULL_HANDLE
        || g_frame_submit_context.frame_retire_timeline == VK_NULL_HANDLE) {
        return g_frame_submit_context.last_submitted_frame_retire_signal_value;
    }
    return renderer::present::frame_retire_timeline_value(
        g_frame_submit_context,
        g_device_context.device);
}

renderer::frame::FrameRetireDestroyContext frame_retire_destroy_context() {
    return renderer::frame::FrameRetireDestroyContext{
        g_device_context.device,
        g_vkDestroyAccelerationStructureKHR,
        g_device_context.allocator,
        g_device_context.destroy_micromap};
}

// Captured before the frame-retire thread starts; both outlive it.
VkDevice g_frame_retire_thread_device = VK_NULL_HANDLE;
VkSemaphore g_frame_retire_thread_timeline = VK_NULL_HANDLE;

std::uint64_t frame_retire_thread_completed_value() {
    std::uint64_t value = 0;
    if (g_frame_retire_thread_device == VK_NULL_HANDLE
        || g_frame_retire_thread_timeline == VK_NULL_HANDLE
        || vkGetSemaphoreCounterValue(
               g_frame_retire_thread_device,
               g_frame_retire_thread_timeline,
               &value)
            != VK_SUCCESS) {
        return 0;
    }
    return value;
}

bool frame_retire_thread_device_blocked() {
    return g_native_device_blocked_for_workers.load(std::memory_order_acquire);
}

void frame_retire_thread_report_error(const char* error) {
    log_line(std::string("NATIVE_RENDERER_FRAME_RETIRE_FAILED error=")
        + (error == nullptr ? "" : error));
}

void start_frame_retire_thread() {
    g_frame_retire_thread.stop();
    g_frame_retire_thread_device = g_device_context.device;
    g_frame_retire_thread_timeline = g_frame_submit_context.frame_retire_timeline;
    renderer::frame::FrameRetireThreadConfig config{};
    config.destroy = frame_retire_destroy_context();
    config.completed_value = frame_retire_thread_completed_value;
    config.device_blocked = frame_retire_thread_device_blocked;
    config.report_error = frame_retire_thread_report_error;
    g_frame_retire_thread.start(config);
}

// The device is terminal: the thread stops and every queued handle is
// abandoned with the rest of the renderer's Vulkan objects.
void abandon_frame_retire_queue() {
    g_frame_retire_thread.stop();
    (void)g_frame_retire_thread.take_queue();
    {
        const std::scoped_lock mailbox_lock(g_section_retire_mailbox_mutex);
        g_section_retire_mailbox.clear();
    }
}

// A frame-resource set the pool replaced. The pool proved its last frame
// retired, so it is destroyed at once, on the frame-retire thread.
void retire_replaced_present_trace_resources(
    renderer::frame::WorldRtPresentTraceResources& resources) {
    renderer::frame::FrameRetireBatch batch{};
    batch.retire_signal_value = resources.last_submitted_frame_retire_signal_value;
    // The mapped camera-history buffer is not an upload staging buffer.
    batch.recycle_upload_buffers = false;
    WorldRtFrameResources frame =
        renderer::frame::take_world_rt_present_trace_resources(resources);
    renderer::frame::clear_world_rt_present_trace_resources(resources);
    batch.buffers.push_back(std::exchange(frame.camera_history, {}));
    batch.buffers.push_back(std::exchange(frame.sheet_tiles, {}));
    for (renderer::device::ImageResource* image : renderer::frame::world_rt_frame_images(frame)) {
        batch.images.push_back(std::exchange(*image, renderer::device::ImageResource{}));
    }
    batch.images.push_back(std::exchange(frame.rr_output, renderer::device::ImageResource{}));
    g_frame_retire_thread.enqueue(std::move(batch));
}

// The frame resources a frame needs now: the trace's images at R and, while
// Ray Reconstruction runs on it, the output at O.
renderer::frame::WorldRtFrameResourceShape present_trace_resource_shape() {
    const VkExtent2D output_extent = present_trace_output_extent();
    const VkExtent2D render_extent = present_trace_render_extent();
    const bool ray_reconstruction = renderer::ngx::rr_active(output_extent);
    return renderer::frame::WorldRtFrameResourceShape{
        render_extent.width,
        render_extent.height,
        sizeof(WorldRtCameraHistoryGpuData),
        ray_reconstruction ? output_extent.width : 0,
        ray_reconstruction ? output_extent.height : 0};
}

void prewarm_world_rt_frame_resource_pool_for_current_swapchain() {
    if (!g_rt_feature_ready || g_present_context.swapchain_images.empty()) {
        return;
    }

    renderer::device::GpuRuntimeContext frame_resource_context = gpu_runtime_context();
    const renderer::frame::WorldRtFrameResourceShape shape = present_trace_resource_shape();
    g_world_rt_frame_resource_prewarm_shape = shape;
    const std::uint64_t completed_frame_retire = completed_frame_retire_timeline_value();
    bool deferred = false;

    while (renderer::frame::reusable_world_rt_frame_resource_pool_slot_count(
               g_present_trace_resource_pool,
               shape,
               completed_frame_retire)
           < k_world_rt_frame_resource_pool_capacity) {
        renderer::frame::WorldRtFrameResourcePoolAcquireResult acquire =
            renderer::frame::reserve_world_rt_frame_resource_pool_prewarm_slot(
                g_present_trace_resource_pool,
                shape,
                completed_frame_retire,
                k_world_rt_frame_resource_pool_capacity);
        if (acquire.pool_exhausted_in_flight) {
            deferred = true;
            break;
        }
        if (!acquire.lease.valid() || !acquire.create_required) {
            break;
        }
        if (acquire.retired_replaced_resources.active) {
            retire_replaced_present_trace_resources(
                acquire.retired_replaced_resources);
        }

        renderer::frame::WorldRtDescriptorCache* descriptor_cache =
            acquire.lease.descriptor_cache();
        if (descriptor_cache == nullptr) {
            renderer::frame::release_world_rt_frame_resources_after_record_failure(
                acquire.lease);
            throw std::runtime_error("world-rt-frame-resource-descriptor-slot-missing");
        }
        try {
            acquire.lease.resources() = renderer::frame::create_world_rt_frame_resources(
                frame_resource_context,
                shape);
            prewarm_world_rt_descriptor_cache(*descriptor_cache);
            renderer::frame::adopt_world_rt_frame_resources(acquire.lease);
            renderer::frame::release_adopted_world_rt_frame_resource_token(
                acquire.lease);
        } catch (const renderer::device::VulkanDeviceLostError&) {
            // Device-loss teardown must retain every allocation under the pool;
            // no Vulkan destruction is safe once terminal state is ambiguous.
            if (acquire.lease.resources().radiance.image != VK_NULL_HANDLE) {
                renderer::frame::adopt_world_rt_frame_resources(acquire.lease);
                renderer::frame::release_adopted_world_rt_frame_resource_token(
                    acquire.lease);
            } else {
                renderer::frame::release_world_rt_frame_resources_after_record_failure(
                    acquire.lease);
            }
            throw;
        } catch (...) {
            renderer::frame::release_and_destroy_world_rt_frame_resources_after_record_failure(
                frame_resource_context,
                acquire.lease);
            throw;
        }
    }
    g_world_rt_frame_resource_prewarm_deferred =
        deferred
        || renderer::frame::reusable_world_rt_frame_resource_pool_slot_count(
               g_present_trace_resource_pool,
               shape,
               completed_frame_retire)
            < k_world_rt_frame_resource_pool_capacity;
}

// Teardown, after the queue is idle: the thread stops and everything it and
// the mailbox still hold is destroyed here.
void destroy_all_world_frame_retire_queue_transients() {
    g_frame_retire_thread.stop();
    renderer::frame::FrameRetireQueue queue = g_frame_retire_thread.take_queue();
    {
        const std::scoped_lock mailbox_lock(g_section_retire_mailbox_mutex);
        queue.pending.insert(
            queue.pending.end(),
            std::make_move_iterator(g_section_retire_mailbox.begin()),
            std::make_move_iterator(g_section_retire_mailbox.end()));
        g_section_retire_mailbox.clear();
    }
    renderer::frame::destroy_all_frame_retire_queue_transients(
        queue,
        frame_retire_destroy_context());
}

void present_frame_after_idle_callback(void*) {
    cleanup_pending_one_time_command_submissions(false);
    if (g_world_rt_frame_resource_prewarm_deferred) {
        prewarm_world_rt_frame_resource_pool_for_current_swapchain();
    }
}

void present_frame_mark_device_blocked_callback(void*, const char* reason) {
    mark_native_device_blocked(reason != nullptr ? reason : "native device blocked");
}

void present_frame_signal_device_blocked_callback(void*, const char* reason) {
    gpu_runtime_mark_device_blocked(
        nullptr,
        reason != nullptr ? std::string(reason) : "present-device-blocked");
}

bool present_frame_terminal_device_blocked_callback(void*) {
    return g_native_device_blocked_for_workers.load(std::memory_order_acquire);
}

void present_frame_reset_temporal_history_callback(void*) {
    reset_temporal_frame_history();
}

void present_frame_after_swapchain_recreate_callback(void*) {
    prewarm_world_rt_frame_resource_pool_for_current_swapchain();
}

bool present_frame_host_copies_done_callback(void*) {
    VkResult status = VK_SUCCESS;
    if (renderer::present::dxgi_draws_done(0, &status)) {
        return true;
    }
    if (status == VK_ERROR_DEVICE_LOST) {
        mark_native_device_blocked(
            "present-device-lost: dxgi_draws_done returned VK_ERROR_DEVICE_LOST");
    }
    return false;
}

renderer::present::PresentFrameCallbacks present_frame_callbacks() {
    renderer::present::PresentFrameCallbacks callbacks{};
    callbacks.after_frame_idle = present_frame_after_idle_callback;
    callbacks.mark_device_blocked = present_frame_mark_device_blocked_callback;
    callbacks.signal_device_blocked = present_frame_signal_device_blocked_callback;
    callbacks.terminal_device_blocked = present_frame_terminal_device_blocked_callback;
    callbacks.reset_temporal_frame_history = present_frame_reset_temporal_history_callback;
    callbacks.after_swapchain_recreate = present_frame_after_swapchain_recreate_callback;
    callbacks.host_copies_done = present_frame_host_copies_done_callback;
    return callbacks;
}

renderer::present::PresentFrameBeginInfo present_frame_begin_info() {
    renderer::present::PresentFrameBeginInfo info{};
    info.present = &g_present_context;
    info.submit = &g_frame_submit_context;
    info.commands = &g_device_context.commands;
    info.device = g_device_context.device;
    info.allocator = g_device_context.allocator;
    info.callbacks = present_frame_callbacks();
    return info;
}

// The waits that order the build queue's writes (device/device_context.h)
// before the submissions on Minecraft's queue that read them: the bake's and
// the frame's, both of the frame the last beginFrame recorded, which took them
// once, after its scene selection (query_completed_build_waits). None for a
// timeline that is absent or has nothing built yet.
std::array<renderer::device::TimelineWait, 2> g_frame_build_waits{};

// The build lane publishes a BLAS, its geometry and its emitters only after
// its timeline passed the batch, so every resource a frame selected is covered
// by the value the timeline has reached once the selection is made. Waiting on
// that value costs no time and still orders the writes before every read;
// waiting on the latest submitted value instead held each frame behind every
// build still in flight. Returns the failed query's result, leaving no wait
// for that timeline, instead of throwing: beginFrame skips the frame and
// counts it.
VkResult query_completed_build_waits(std::array<renderer::device::TimelineWait, 2>& waits) {
    waits = {};
    const auto completed = [](const VkSemaphore timeline, renderer::device::TimelineWait& wait) {
        if (timeline == VK_NULL_HANDLE) {
            return VK_SUCCESS;
        }
        std::uint64_t value = 0;
        const VkResult queried = vkGetSemaphoreCounterValue(g_device_context.device, timeline, &value);
        if (queried == VK_SUCCESS && value != 0) {
            wait.semaphore = timeline;
            wait.value = value;
        }
        return queried;
    };
    VkResult queried = completed(g_scene_residency_lane.timeline_semaphore(), waits[0]);
    // Each build batch waited for its textures' uploads already; this orders
    // the texture pages' writes before the reads directly too.
    if (queried == VK_SUCCESS && g_texture_uploads != nullptr) {
        queried = completed(g_texture_uploads->timeline(), waits[1]);
    }
    return queried;
}

renderer::present::PresentFrameSubmitInfo present_frame_submit_info() {
    renderer::present::PresentFrameSubmitInfo info{};
    info.present = &g_present_context;
    info.submit = &g_frame_submit_context;
    info.device = g_device_context.device;
    info.queue = g_device_context.queue;
    info.queue_submit_mutex = &g_vulkan_queue_mutex;
    info.frame_index = g_frame_index;
    info.present_seconds = monotonic_seconds();
    for (const renderer::device::TimelineWait& wait : g_frame_build_waits) {
        if (wait.semaphore != VK_NULL_HANDLE) {
            info.timeline_sync.waits.push_back(
                renderer::present::FrameSubmitTimelineWait{
                    wait.semaphore,
                    wait.value,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT});
        }
    }
    info.callbacks = present_frame_callbacks();
    return info;
}

bool skip_world_frame_if_present_slot_busy() {
    const VkResult fence_status =
        renderer::present::frame_fence_status(g_frame_submit_context, g_device_context.device);
    if (fence_status == VK_NOT_READY) {
        constexpr const char* reason = "present-frame-slot-busy";
        g_present_trace_last_error = reason;
        renderer::present::clear_present_frame_recorded(g_frame_submit_context);
        return true;
    }
    if (fence_status == VK_ERROR_DEVICE_LOST) {
        const std::string reason =
            "present-device-lost: vkGetFenceStatus frame preflight returned VK_ERROR_DEVICE_LOST";
        g_present_trace_last_error = reason;
        mark_native_device_blocked(reason);
        return true;
    }
    check(fence_status, "vkGetFenceStatus frame preflight");
    return false;
}

PreparedPresentTraceFrameResources acquire_present_trace_frame_resources(
    const renderer::frame::WorldRtFrameResourceShape& shape) {
    renderer::frame::WorldRtFrameResourcePoolAcquireResult acquire =
        renderer::frame::acquire_world_rt_frame_resource_pool_slot(
            g_present_trace_resource_pool,
            shape,
            completed_frame_retire_timeline_value(),
            k_world_rt_frame_resource_pool_capacity);
    if (acquire.pool_exhausted_in_flight) {
        PreparedPresentTraceFrameResources skipped{};
        skipped.skip_reason = "world-rt-frame-resources-in-flight";
        return skipped;
    }
    if (acquire.retired_replaced_resources.active) {
        retire_replaced_present_trace_resources(acquire.retired_replaced_resources);
    }

    PreparedPresentTraceFrameResources prepared{};
    prepared.lease = std::move(acquire.lease);
    prepared.reused = acquire.reused;
    prepared.created = acquire.create_required;
    if (acquire.reused) {
        if (prepared.lease.descriptor_cache() == nullptr) {
            renderer::device::GpuRuntimeContext context = gpu_runtime_context();
            renderer::frame::release_and_destroy_world_rt_frame_resources_after_record_failure(
                context,
                prepared.lease);
            throw std::runtime_error("world-rt-frame-resource-descriptor-slot-missing");
        }
        prepared.acquired = true;
        return prepared;
    }
    renderer::frame::release_world_rt_frame_resources_after_record_failure(
        prepared.lease);
    // The pool is short: a failed frame destroyed a slot, or a prewarm failed.
    // The next frame prewarms it again.
    g_world_rt_frame_resource_prewarm_deferred = true;
    PreparedPresentTraceFrameResources skipped{};
    skipped.skip_reason = "world-rt-frame-resources-not-prewarmed";
    return skipped;

}

void return_present_trace_frame_resources(
    PreparedPresentTraceFrameResources& prepared) {
    if (!prepared.acquired) {
        return;
    }
    renderer::frame::adopt_world_rt_frame_resources(prepared.lease);
    renderer::frame::release_adopted_world_rt_frame_resource_token(
        prepared.lease);
    prepared = {};
}

renderer::frame::WorldRtTlasDevice world_rt_tlas_device() {
    renderer::frame::WorldRtTlasDevice device{};
    device.runtime = gpu_runtime_context();
    device.scratch_alignment =
        g_device_context.accel_properties.minAccelerationStructureScratchOffsetAlignment;
    device.create_acceleration_structure = g_vkCreateAccelerationStructureKHR;
    device.destroy_acceleration_structure = g_vkDestroyAccelerationStructureKHR;
    device.get_build_sizes = g_vkGetAccelerationStructureBuildSizesKHR;
    device.cmd_build_acceleration_structures = g_vkCmdBuildAccelerationStructuresKHR;
    device.get_acceleration_structure_address = g_vkGetAccelerationStructureDeviceAddressKHR;
    return device;
}

// PG §3.13: a camera that moved this far since the previous frame cut to
// another view (a teleport, a respawn), and Ray Reconstruction starts over.
constexpr float k_rr_camera_cut_blocks = 16.0f;
// The near plane of Ray Reconstruction's view-to-clip matrix: Minecraft's.
constexpr float k_rr_near_plane_blocks = 0.05f;

renderer::ngx::RrImage rr_image(
    const renderer::device::ImageResource& image,
    const VkImageUsageFlags usage = renderer::frame::kWorldRtRrInputUsage) {
    renderer::ngx::RrImage wrapped{};
    wrapped.image = image.image;
    wrapped.view = image.view;
    wrapped.format = image.format;
    wrapped.extent = VkExtent2D{image.width, image.height};
    wrapped.usage = usage;
    return wrapped;
}

VkImageMemoryBarrier2 rr_image_barrier(
    const VkImage image,
    const VkImageLayout before,
    const VkImageLayout after,
    const VkPipelineStageFlags2 source_stage,
    const VkAccessFlags2 source_access,
    const VkPipelineStageFlags2 destination_stage,
    const VkAccessFlags2 destination_access) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = source_stage;
    barrier.srcAccessMask = source_access;
    barrier.dstStageMask = destination_stage;
    barrier.dstAccessMask = destination_access;
    barrier.oldLayout = before;
    barrier.newLayout = after;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return barrier;
}

// RR §3.4.9: both matrices are row-major and multiply a row vector from the
// left (v' = v M), in absolute world coordinates (dlss_rr.h, UNVERIFIED).
// World to view takes the raygen's camera basis (shaders/world_rt.rgen): x
// right, y up and z forward.
std::array<float, 16> rr_world_to_view(const WorldRtPushConstants& push) {
    const float* origin = push.camera_origin;
    const auto offset = [origin](const float* axis) {
        return -(axis[0] * origin[0] + axis[1] * origin[1] + axis[2] * origin[2]);
    };
    const float* right = push.camera_right;
    const float* up = push.camera_up;
    const float* forward = push.camera_forward;
    return {
        right[0], up[0], forward[0], 0.0f,
        right[1], up[1], forward[1], 0.0f,
        right[2], up[2], forward[2], 0.0f,
        offset(right), offset(up), offset(forward), 1.0f};
}

// View to clip: the raygen's pinhole as a left-handed perspective, clip y up
// and depth from 0 at the near plane to 1 at infinity, without the jitter.
std::array<float, 16> rr_view_to_clip(const WorldRtPushConstants& push) {
    const float half_fov_radians =
        std::max(push.camera_forward[3], 1.0f) * 0.5f * 0.017453292519943295769f;
    const float tan_half_fov = std::tan(half_fov_radians);
    const float aspect = std::max(push.camera_origin[3], 0.01f);
    return {
        1.0f / (tan_half_fov * aspect), 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f / tan_half_fov, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 1.0f,
        0.0f, 0.0f, -k_rr_near_plane_blocks, 0.0f};
}

// Row-major 4x4 matrices of row vectors (v' = v M), in double while they are
// combined; Streamline takes them in float.
using FrameGenerationMatrix = std::array<double, 16>;

FrameGenerationMatrix frame_generation_multiply(const FrameGenerationMatrix& a, const FrameGenerationMatrix& b) {
    FrameGenerationMatrix result{};
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) sum += a[row * 4 + k] * b[k * 4 + column];
            result[row * 4 + column] = sum;
        }
    }
    return result;
}

// Gauss-Jordan with partial pivoting; the identity for a singular matrix.
FrameGenerationMatrix frame_generation_inverse(FrameGenerationMatrix m) {
    FrameGenerationMatrix inverse{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    for (int column = 0; column < 4; ++column) {
        int pivot = column;
        for (int row = column + 1; row < 4; ++row) {
            if (std::abs(m[row * 4 + column]) > std::abs(m[pivot * 4 + column])) pivot = row;
        }
        if (std::abs(m[pivot * 4 + column]) < 1e-300) return FrameGenerationMatrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        for (int k = 0; k < 4; ++k) {
            std::swap(m[column * 4 + k], m[pivot * 4 + k]);
            std::swap(inverse[column * 4 + k], inverse[pivot * 4 + k]);
        }
        const double scale = 1.0 / m[column * 4 + column];
        for (int k = 0; k < 4; ++k) {
            m[column * 4 + k] *= scale;
            inverse[column * 4 + k] *= scale;
        }
        for (int row = 0; row < 4; ++row) {
            if (row == column) continue;
            const double factor = m[row * 4 + column];
            for (int k = 0; k < 4; ++k) {
                m[row * 4 + k] -= factor * m[column * 4 + k];
                inverse[row * 4 + k] -= factor * inverse[column * 4 + k];
            }
        }
    }
    return inverse;
}

// rr_view_to_clip's pinhole for a field of view (degrees) and aspect ratio.
FrameGenerationMatrix frame_generation_view_to_clip(float fov_degrees, float aspect_ratio) {
    const double tan_half_fov = std::tan(std::max(fov_degrees, 1.0f) * 0.5 * 0.017453292519943295769);
    const double aspect = std::max(aspect_ratio, 0.01f);
    return {
        1.0 / (tan_half_fov * aspect), 0.0, 0.0, 0.0,
        0.0, 1.0 / tan_half_fov, 0.0, 0.0,
        0.0, 0.0, 1.0, 1.0,
        0.0, 0.0, -static_cast<double>(k_rr_near_plane_blocks), 0.0};
}

std::array<float, 16> frame_generation_floats(const FrameGenerationMatrix& m) {
    std::array<float, 16> result{};
    for (std::size_t i = 0; i < m.size(); ++i) result[i] = static_cast<float>(m[i]);
    return result;
}

// DLSS Frame Generation's camera for the frame (Streamline ProgrammingGuide.md
// §2.11.1): the raygen's pinhole now and in the previous frame (the camera
// history's previous basis, field of view and aspect, which its motion
// vectors were made with), unjittered. clipToPrevClip = clipToView *
// viewToPrevView * prevViewToClip, with the camera's translation taken
// relative to the current position so float precision does not depend on
// where the world is (sl_matrix_helpers.h, calcCameraToPrevCamera).
renderer::present::streamline::Camera frame_generation_camera(
    const renderer::frame::WorldRtPreparedFrameConstants& constants,
    const renderer::frame::WorldRtTemporalFrameState& temporal,
    const VkExtent2D render_extent) {
    const WorldRtCameraHistoryGpuData& history = constants.camera_history;
    const FrameGenerationMatrix view_to_clip =
        frame_generation_view_to_clip(constants.push.camera_forward[3], constants.push.camera_origin[3]);
    const FrameGenerationMatrix prev_view_to_clip =
        frame_generation_view_to_clip(history.previous_forward[3], history.previous_origin[3]);
    const FrameGenerationMatrix clip_to_view = frame_generation_inverse(view_to_clip);
    const auto dot = [](const float* a, const float* b) {
        return static_cast<double>(a[0]) * b[0] + static_cast<double>(a[1]) * b[1] + static_cast<double>(a[2]) * b[2];
    };
    const float* right = history.current_right;
    const float* up = history.current_up;
    const float* forward = history.current_forward;
    const float* prev_right = history.previous_right;
    const float* prev_up = history.previous_up;
    const float* prev_forward = history.previous_forward;
    const float moved[3]{history.current_origin[0] - history.previous_origin[0],
        history.current_origin[1] - history.previous_origin[1],
        history.current_origin[2] - history.previous_origin[2]};
    // viewToWorld has the rows right, up, forward and the origin; the inverse
    // of the previous one maps the world into the previous view.
    const FrameGenerationMatrix view_to_prev_view{
        dot(right, prev_right), dot(right, prev_up), dot(right, prev_forward), 0.0,
        dot(up, prev_right), dot(up, prev_up), dot(up, prev_forward), 0.0,
        dot(forward, prev_right), dot(forward, prev_up), dot(forward, prev_forward), 0.0,
        dot(moved, prev_right), dot(moved, prev_up), dot(moved, prev_forward), 1.0};
    const FrameGenerationMatrix clip_to_prev_clip = frame_generation_multiply(
        frame_generation_multiply(clip_to_view, view_to_prev_view), prev_view_to_clip);

    renderer::present::streamline::Camera camera{};
    camera.view_to_clip = frame_generation_floats(view_to_clip);
    camera.clip_to_view = frame_generation_floats(clip_to_view);
    camera.clip_to_prev_clip = frame_generation_floats(clip_to_prev_clip);
    camera.prev_clip_to_clip = frame_generation_floats(frame_generation_inverse(clip_to_prev_clip));
    camera.jitter = {history.current_jitter[0], history.current_jitter[1]};
    // Render pixels to the normalised screen (ProgrammingGuideDLSS_G.md §7.0).
    camera.mvec_scale = {1.0f / static_cast<float>(std::max(render_extent.width, 1u)),
        1.0f / static_cast<float>(std::max(render_extent.height, 1u))};
    camera.position = {history.current_origin[0], history.current_origin[1], history.current_origin[2]};
    camera.right = {right[0], right[1], right[2]};
    camera.up = {up[0], up[1], up[2]};
    camera.forward = {forward[0], forward[1], forward[2]};
    camera.near_plane = k_rr_near_plane_blocks;
    // Infinite projection; the sky's distance stands for the far plane.
    camera.far_plane = 65504.0f;
    camera.vertical_fov = std::max(constants.push.camera_forward[3], 1.0f) * 0.017453292519943295769f;
    camera.aspect = std::max(constants.push.camera_origin[3], 0.01f);
    // As Ray Reconstruction resets: no previous frame to follow, or a cut.
    camera.reset = !constants.motion_history_available || !temporal.jitter_history_available
        || moved[0] * moved[0] + moved[1] * moved[1] + moved[2] * moved[2]
            > k_rr_camera_cut_blocks * k_rr_camera_cut_blocks;
    return camera;
}

// The ring image's frame generation depth and motion at the render extent.
// Images of another size retire with the last submitted frame: the image was
// acquired, so Minecraft's last read of it (the presenter's copy) is done.
bool ensure_frame_generation_images(
    renderer::present::SwapchainImageState& image,
    const VkExtent2D extent) {
    if (image.frame_generation_depth.image != VK_NULL_HANDLE
        && image.frame_generation_depth.width == extent.width
        && image.frame_generation_depth.height == extent.height) {
        return true;
    }
    if (image.frame_generation_depth.image != VK_NULL_HANDLE || image.frame_generation_motion.image != VK_NULL_HANDLE) {
        renderer::frame::FrameRetireBatch batch{};
        batch.retire_signal_value = g_frame_submit_context.last_submitted_frame_retire_signal_value;
        batch.recycle_upload_buffers = false;
        for (renderer::device::ImageResource* frame_image : {&image.frame_generation_depth, &image.frame_generation_motion}) {
            if (frame_image->image != VK_NULL_HANDLE) batch.images.push_back(*frame_image);
            *frame_image = {};
        }
        g_frame_retire_thread.enqueue(std::move(batch));
    }
    image.frame_generation_valid = false;
    try {
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        image.frame_generation_depth = renderer::device::create_storage_image(runtime, extent.width, extent.height,
            VK_FORMAT_R32_SFLOAT, usage | VK_IMAGE_USAGE_SAMPLED_BIT);
        image.frame_generation_motion =
            renderer::device::create_storage_image(runtime, extent.width, extent.height, VK_FORMAT_R16G16_SFLOAT, usage);
        renderer::present::write_weather_depth_set(g_device_context.device, image);
        return true;
    } catch (...) {
        // Out of memory: frame generation is omitted for this image until a
        // later frame can make them.
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        renderer::device::destroy_image(runtime, image.frame_generation_depth);
        renderer::device::destroy_image(runtime, image.frame_generation_motion);
        return false;
    }
}

// A camera light switched on or off, or a torch taken into or out of a hand,
// since the last frame Ray Reconstruction took: the picture changes at once
// (owner, 11-05: the flashlight's light lingered; 11-06: "Instead of
// resetting, we can use a reactive mask and flash the entire screen to force
// it"). RR follows it (rr_respond); a model that takes no mask resets its
// history. SHaRC's cache holds none of their light
// (minecraft_water_light.hlsli, CameraLightAtCacheVertex) and the exposure
// follows the picture, so nothing else starts over. Only the switch does: a
// brightness or beam angle that changes, a slider step or the angle's turn,
// is followed by RR's history as any light's is, where resetting it at each
// step reset it 606 times in one slider drag (owner's 11-06 run).
void note_camera_lights(const WorldRtCameraHistoryGpuData& history) {
    const auto shines = [](const float (&rgb)[4]) { return rgb[0] > 0.0f || rgb[1] > 0.0f || rgb[2] > 0.0f; };
    const std::array<bool, 2> lights{shines(history.held_torch_intensity), shines(history.flashlight_intensity)};
    if (g_rr_camera_lights_known && lights != g_rr_camera_lights && !rr_respond("camera-lights")) {
        g_rr_history_reset = true;
        log_line("NATIVE_RENDERER_RR_RESET reason=camera-lights");
    }
    g_rr_camera_lights = lights;
    g_rr_camera_lights_known = true;
}

// A bolt's flash starting or ending since the last frame Ray Reconstruction
// took: ClientLevel's sky flash, which lights the whole sky and the world
// under it, and the bolt's own, which lights the rain clouds around it
// (world_rt_clouds.glsl). A strike flickers, and each start and end counts. RR
// follows them (rr_respond); a model that takes no mask keeps its history, as
// a reset at each flicker would drop it all through a strike. Minecraft's Hide
// Lightning Flashes holds both off.
void note_lightning(const WorldRtCameraHistoryGpuData& history) {
    const std::array<bool, 2> lightning{
        history.sky.flash[2] > 0.0f, history.visuals.weather.lightning[3] > 0.0f};
    if (g_rr_lightning_known && lightning != g_rr_lightning) {
        rr_respond("lightning");
    }
    g_rr_lightning = lightning;
    g_rr_lightning_known = true;
}

// Records Ray Reconstruction from the frame's trace at R into its output at
// O (RR §5.4). True when the output holds this frame; otherwise the frame
// shows the trace and the next evaluate resets (dlss_rr.h). Every image ends
// in GENERAL, the guides and the output visible to the present pass's
// compute reads. Both path tracers hand it the particle sheets' layer.
// RTXPT's real-time passes, which write their images from their ray tracing
// and compute stages, hand it the reflections' motion for the specular hit
// distance, and the sheets' own motion.
bool record_ray_reconstruction(
    const VkCommandBuffer cmd,
    const WorldRtFrameResources& frame,
    const renderer::frame::WorldRtPreparedFrameConstants& constants,
    const renderer::frame::WorldRtTemporalFrameState& temporal) {
    const bool rtxpt = rtxpt_realtime();
    const std::array<const renderer::device::ImageResource*, 9> read{&frame.radiance, &frame.diffuse_albedo,
        &frame.specular_albedo, &frame.normal_roughness, &frame.motion_vector, &frame.linear_depth,
        rtxpt ? &frame.specular_motion_vector : &frame.specular_hit_distance, &frame.transparency,
        &frame.transparency_motion};
    const std::size_t read_count = rtxpt ? read.size() : read.size() - 1;
    const VkPipelineStageFlags2 written = rtxpt
        ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        : VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    // PG §3.4: the inputs in a read state (sampled images), the output in a
    // storage state; its old contents are discarded.
    std::array<VkImageMemoryBarrier2, read.size() + 1> barriers{};
    for (std::size_t index = 0; index < read_count; ++index) {
        barriers[index] = rr_image_barrier(read[index]->image,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            written, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
    }
    barriers[read_count] = rr_image_barrier(frame.rr_output.image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(read_count + 1);
    dependency.pImageMemoryBarriers = barriers.data();
    vkCmdPipelineBarrier2(cmd, &dependency);

    const WorldRtCameraHistoryGpuData& history = constants.camera_history;
    note_camera_lights(history);
    note_lightning(history);
    const float cut_x = history.current_origin[0] - history.previous_origin[0];
    const float cut_y = history.current_origin[1] - history.previous_origin[1];
    const float cut_z = history.current_origin[2] - history.previous_origin[2];
    renderer::ngx::RrEvaluateInputs inputs{};
    inputs.render_extent = VkExtent2D{frame.radiance.width, frame.radiance.height};
    inputs.output_extent = VkExtent2D{frame.rr_output.width, frame.rr_output.height};
    inputs.color = rr_image(frame.radiance);
    inputs.diffuse_albedo = rr_image(frame.diffuse_albedo);
    inputs.specular_albedo = rr_image(frame.specular_albedo);
    inputs.normal_roughness = rr_image(frame.normal_roughness);
    inputs.motion_vectors = rr_image(frame.motion_vector);
    inputs.depth = rr_image(frame.linear_depth);
    inputs.transparency_layer = rr_image(frame.transparency);
    if (rtxpt) {
        inputs.specular_motion_vectors = rr_image(frame.specular_motion_vector);
        inputs.transparency_motion = rr_image(frame.transparency_motion);
    } else {
        inputs.specular_hit_distance = rr_image(frame.specular_hit_distance);
    }
    inputs.output = rr_image(frame.rr_output, renderer::frame::kWorldRtRrOutputUsage);
    // While a change of light is fresh (rr_respond), RR takes the
    // responsivity mask, +1 over the whole view.
    if (g_rr_responsive_frames > 0 && renderer::ngx::rr_takes_responsivity()) {
        inputs.responsivity = rr_image(frame.responsivity);
    }
    // The jitter the raygen offset this frame's rays by, in render pixels.
    inputs.jitter_x = history.current_jitter[0];
    inputs.jitter_y = history.current_jitter[1];
    inputs.frame_time_delta_ms = history.present_timing[0] * 1000.0f;
    inputs.world_to_view = rr_world_to_view(constants.push);
    inputs.view_to_clip = rr_view_to_clip(constants.push);
    // PG §3.13: no previous frame to follow (the first frame, a world
    // transition, a new swapchain or render extent, another path tracer) or
    // a camera cut.
    inputs.reset = !temporal.jitter_history_available || g_rr_history_reset
        || cut_x * cut_x + cut_y * cut_y + cut_z * cut_z
            > k_rr_camera_cut_blocks * k_rr_camera_cut_blocks;
    const bool evaluated = renderer::ngx::rr_evaluate(cmd, inputs);
    if (evaluated) {
        g_rr_history_reset = false;
        if (g_rr_responsive_frames > 0) {
            --g_rr_responsive_frames;
        }
    }

    // PG §3.4: NGX leaves the images in the states it was given them in.
    for (std::size_t index = 0; index < read_count; ++index) {
        barriers[index] = rr_image_barrier(read[index]->image,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
    barriers[read_count] = rr_image_barrier(frame.rr_output.image,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    vkCmdPipelineBarrier2(cmd, &dependency);
    return evaluated;
}

// Draws the frame's strikes on `shown` from the frame's camera, behind what
// its view depth hides; `reconstructed` where `shown` is Ray
// Reconstruction's output, which carries no jitter.
void draw_lightning(
    const VkCommandBuffer cmd,
    const std::uint32_t slot,
    const WorldRtFrameResources& frame,
    const renderer::frame::WorldRtPreparedFrameConstants& constants,
    const renderer::device::ImageResource& shown,
    const bool reconstructed) {
    const renderer::frame::WorldRtLightningFrame lightning = renderer::frame::world_rt_lightning_frame();
    const WorldRtCameraHistoryGpuData& history = constants.camera_history;
    // From under water the sky shows through the surface, where the paths'
    // refracted rays see the bolt (minecraft_lightning.hlsli).
    if (lightning.strikes.empty() || history.visuals.info[0] != 0) {
        return;
    }
    renderer::frame::WorldRtBoltPassInput input{};
    std::copy_n(history.current_origin, 3, input.view.origin);
    std::copy_n(history.current_right, 3, input.view.right);
    std::copy_n(history.current_up, 3, input.view.up);
    std::copy_n(history.current_forward, 3, input.view.forward);
    input.view.tan_half_fov_y =
        std::tan(0.5f * std::max(constants.push.camera_forward[3], 1.0f) * 0.017453292519943295769f);
    input.view.aspect = std::max(constants.push.camera_origin[3], 0.01f);
    input.view.width = shown.width;
    input.view.height = shown.height;
    input.strikes = lightning.strikes;
    input.intensity_per_metre = lightning.intensity_per_metre;
    std::copy_n(lightning.colour, 3, input.colour);
    input.target = shown.view;
    input.depth = frame.linear_depth.view;
    input.depth_extent = VkExtent2D{frame.linear_depth.width, frame.linear_depth.height};
    // The depth lies jittered: the unjittered output looks it up where its
    // rays went; the trace's own picture, as jittered, where its pixels lie.
    if (reconstructed) {
        input.jitter[0] = history.current_jitter[0];
        input.jitter[1] = history.current_jitter[1];
    }
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    renderer::device::begin_gpu_label(cmd, "Lightning");
    (void)renderer::frame::record_world_rt_bolt(runtime, g_world_rt_bolt, slot, cmd, input);
    renderer::device::end_gpu_label(cmd);
}

// The water the camera's biome colour picks among the frame's optical
// classes, as the GLSL trace picks it (shaders/world_rt_water.glsl,
// waterMedium): an exact anchor's own, else the anchors' weighted by the
// inverse fourth power of their distance from it. Its absorption and
// scattering (1/m) and its phase function's asymmetry. RTXPT's water takes
// it only where its water map holds no water near (shaders/rtxpt/
// minecraft_water.hlsli, WaterMediumAt).
struct CameraWater {
    std::array<float, 3> absorption{};
    std::array<float, 3> scattering{};
    float asymmetry = 0.0f;
};

CameraWater camera_water(const renderer::frame::WorldRtVisualsGpuData& visuals) {
    const int count = std::clamp(visuals.info[1], 0, static_cast<int>(renderer::frame::kWorldRtWaterClassSlots));
    std::array<double, 7> sum{};
    double total = 0.0;
    for (int index = 0; index < count; ++index) {
        const renderer::frame::WorldRtWaterClassGpuData& water = visuals.water_classes[index];
        double distance_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double offset = static_cast<double>(visuals.camera_water_colour[axis]) - water.anchor[axis];
            distance_squared += offset * offset;
        }
        const bool exact = distance_squared < 1.0e-8;
        const double weight = exact ? 1.0 : 1.0 / (distance_squared * distance_squared);
        if (exact) {
            sum = {};
            total = 0.0;
        }
        for (int axis = 0; axis < 3; ++axis) {
            sum[axis] += weight * water.absorption[axis];
            sum[3 + axis] += weight * water.scattering[axis];
        }
        sum[6] += weight * water.absorption[3];
        total += weight;
        if (exact) {
            break;
        }
    }
    CameraWater water;
    if (!(total > 0.0)) {
        return water;
    }
    for (int axis = 0; axis < 3; ++axis) {
        water.absorption[axis] = static_cast<float>(sum[axis] / total);
        water.scattering[axis] = static_cast<float>(sum[3 + axis] / total);
    }
    water.asymmetry = static_cast<float>(sum[6] / total);
    return water;
}

// The frame's call into RTXPT's record, its bake, the bake's lights, the
// bake's submission and its steps before it (µs; RtxptFrameResult), for
// the frame record's hitch line; none on a frame RTXPT did not trace.
struct RtxptRecordMicros {
    std::uint64_t record = 0;
    std::uint64_t bake = 0;
    std::uint64_t bake_lights = 0;
    std::uint64_t bake_submit = 0;
    std::array<std::uint32_t, 7> bake_steps{};
};
RtxptRecordMicros g_rtxpt_record_micros;

// RTXPT's field of waves for the frame (rtxpt/water_wave_field.h), which its
// rays and the water's surface read; none without RTXPT or waves. Throws only
// for a lost device.
renderer::rtxpt::WaterWaveView record_water_waves(const VkCommandBuffer cmd) {
    if (!g_rtxpt_trace || !g_water_waves.ready()) {
        return {};
    }
    const FrameWaves frame = frame_waves();
    return g_water_waves.record(gpu_runtime_context(), cmd, frame.waves, frame.step);
}

// RTXPT's water surface about the camera for the frame (rtxpt/water_surface.h),
// its instance among the frame's own, moved by the frame's field; none
// without RTXPT, at the water setting's High, whose flat faces take the waves
// alone, or at a wave height of none. Throws only for a lost device.
renderer::rtxpt::WaterSurfaceView record_water_surface(const renderer::frame::WorldRtTlasDevice& device,
    const VkCommandBuffer cmd, renderer::frame::WorldRtFrameInstances& instances,
    const renderer::rtxpt::WaterWaveView& field) {
    const renderer::rtxpt::RtxptSettings& settings = g_renderer_settings.rtxpt;
    if (!g_rtxpt_trace || !g_water_surface.ready() || settings.water_quality != renderer::rtxpt::RtxptWaterQuality::ultra
        || !(settings.water_wave_height > 0.0f)) {
        return {};
    }
    renderer::rtxpt::WaterSurfaceInput input{};
    input.cmd = cmd;
    input.camera[0] = static_cast<float>(g_present_camera_x);
    input.camera[1] = static_cast<float>(g_present_camera_y);
    input.camera[2] = static_cast<float>(g_present_camera_z);
    input.waves = frame_waves().waves;
    input.field = field;
    const renderer::rtxpt::WaterMapView map = g_rtxpt_frame.water_map();
    input.water_map = map.address;
    input.water_map_size = map.size;
    input.water_map_window[0] = map.window[0];
    input.water_map_window[1] = map.window[1];
    return g_water_surface.record(device, input, instances);
}

// Ultra relief's carved sections for the frame (rtxpt/relief_surface.h),
// overriding their instances and rows in the selection the section table and
// the TLAS are about to take. Run in every frame RTXPT traces: at any other
// relief setting, or without normal maps, it gives back what it made. What it
// lets go of leaves with the frame-retire queue. Throws only for a lost device.
void record_relief_surface(const renderer::frame::WorldRtTlasDevice& device, const VkCommandBuffer cmd,
    const std::uint32_t slot, renderer::frame::WorldRtSceneSelection& selection) {
    if (!g_rtxpt_trace || !g_relief_surface.ready() || g_texture_uploads == nullptr) {
        return;
    }
    const renderer::rtxpt::RtxptSettings& settings = g_renderer_settings.rtxpt;
    renderer::rtxpt::ReliefSurfaceInput input{};
    input.cmd = cmd;
    input.slot = slot;
    input.texture_set = g_texture_uploads->heap().set();
    input.camera[0] = g_present_camera_x;
    input.camera[1] = g_present_camera_y;
    input.camera[2] = g_present_camera_z;
    input.active = settings.relief == renderer::rtxpt::RtxptRelief::ultra && settings.relief_depth > 0.0f
        && (g_material_features.load(std::memory_order_relaxed) & renderer::frame::kWorldRtMaterialNormalMaps) != 0;
    input.depth = settings.relief_depth;
    input.filter = settings.relief_filter;
    input.from_normals = settings.relief_from_normals;
    input.pixel_angle = 2.0f * std::tan(0.5f * std::max(g_present_camera_fov_degrees, 1.0f) * 0.017453292519943295769f)
        / static_cast<float>(std::max(present_trace_render_extent().height, 1u));
    input.loading = g_world_loading.load(std::memory_order_relaxed) || g_world_warming.load(std::memory_order_relaxed);
    renderer::frame::FrameRetireBatch retired{};
    input.previous_submitted = g_relief_submitted;
    g_relief_submitted = false;
    g_relief_surface.update(device, input, selection, retired);
    if (!renderer::frame::frame_retire_batch_empty(retired)) {
        retired.retire_signal_value = g_frame_submit_context.last_submitted_frame_retire_signal_value;
        retired.recycle_upload_buffers = false;
        g_frame_retire_thread.enqueue(std::move(retired));
    }
    // What it holds and has left out, when that changed, at most every 2 s.
    static renderer::rtxpt::ReliefSurfaceStatus logged{};
    static std::chrono::steady_clock::time_point logged_at{};
    const renderer::rtxpt::ReliefSurfaceStatus status = g_relief_surface.status();
    const auto now = std::chrono::steady_clock::now();
    if (status != logged && now - logged_at >= std::chrono::seconds(2)) {
        logged = status;
        logged_at = now;
        log_line("RELIEF_SURFACE sections=" + std::to_string(status.sections)
            + " shells=" + std::to_string(status.shells)
            + " mib=" + std::to_string(status.bytes >> 20) + " pending=" + std::to_string(status.pending)
            + " facesOmitted=" + std::to_string(status.omitted_faces)
            + " memoryOmitted=" + std::to_string(status.omitted_memory) + " lost=" + std::to_string(status.lost)
            + " remade=" + std::to_string(status.remade));
    }
}

// RTXPT's path tracer traces the frame in place of the GLSL trace
// (rtxpt/rtxpt_frame.h). The frame's images are cleared when they are new:
// the reference mode leaves the guides the present pass meters by
// (shaders/world_rt_exposure_meter.comp) unwritten, so every sample meters as
// a surface's and none as lit. The real-time passes write the guides, at the
// frame's jitter and with its textures' level of detail bias, for Ray
// Reconstruction, and draw the particle sheets over the sheets' own TLAS
// (null for a frame without sheets) into its transparency layer. The trace's
// stamps bracket it all; in real time the overlay's hold the next frame's
// sky cube, beside its launch.
renderer::frame::WorldRtFrameGraphRecordResult record_rtxpt_frame(
    const VkCommandBuffer cmd,
    const std::uint32_t slot,
    WorldRtFrameResources& resources,
    const renderer::frame::WorldRtTlas& tlas,
    const VkAccelerationStructureKHR sheets_tlas,
    const renderer::frame::WorldRtSectionTableWrite& section_table,
    const renderer::frame::WorldRtSceneSelection& selection,
    const renderer::frame::WorldRtPreparedFrameConstants& constants,
    const renderer::frame::WorldRtFrameGraphFrameInput& graph,
    const renderer::rtxpt::WaterWaveView& wave_field,
    const renderer::rtxpt::WaterSurfaceView& water_surface) {
    const VkDescriptorSet texture_set = graph.texture_set;
    if (!resources.storage_images_initialized) {
        const auto images = renderer::frame::world_rt_frame_images(resources);
        std::array<VkImageMemoryBarrier2, images.size()> barriers{};
        for (std::size_t index = 0; index < images.size(); ++index) {
            VkImageMemoryBarrier2& barrier = barriers[index];
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = images[index]->image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size());
        dependency.pImageMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(cmd, &dependency);
        const VkClearColorValue zero{};
        // RR's responsivity mask, +1 everywhere (rr_respond).
        const VkClearColorValue responsive{{1.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        // Every image but the radiance, which the trace fills.
        for (std::size_t index = 1; index < images.size(); ++index) {
            vkCmdClearColorImage(cmd, images[index]->image, VK_IMAGE_LAYOUT_GENERAL,
                images[index] == &resources.responsivity ? &responsive : &zero, 1, &range);
        }
        VkMemoryBarrier2 cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        cleared.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        cleared.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        cleared.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        cleared.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
        // The mask is only read from here on, by Ray Reconstruction.
        const VkImageMemoryBarrier2 mask_to_read = rr_image_barrier(resources.responsivity.image,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
        VkDependencyInfo after{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        after.memoryBarrierCount = 1;
        after.pMemoryBarriers = &cleared;
        after.imageMemoryBarrierCount = 1;
        after.pImageMemoryBarriers = &mask_to_read;
        vkCmdPipelineBarrier2(cmd, &after);
    }

    g_rtxpt_emitter_rows.clear();
    for (const std::uint32_t custom_index : selection.emitter_sections()) {
        const renderer::scene::GpuSectionHitEntry& row = selection.row(custom_index);
        if (row.emitter_count > 0 && row.materials != 0) {
            renderer::rtxpt::EmitterRow& lights = g_rtxpt_emitter_rows.emplace_back(renderer::rtxpt::EmitterRow{
                custom_index, static_cast<std::uint32_t>(row.emitter_count), row.materials + row.emitters_offset,
                row.materials});
            const renderer::scene::LightTreeBounds& bounds = selection.light_root(custom_index);
            std::copy(std::begin(bounds.min), std::end(bounds.min), lights.bounds_min);
            std::copy(std::begin(bounds.max), std::end(bounds.max), lights.bounds_max);
            const renderer::frame::WorldRtSceneSelection::MergedLights merged = selection.merged_lights(custom_index);
            if (merged.count > 0) {
                lights.merged = lights.emitters + merged.offset;
                lights.merged_count = merged.count;
            }
        }
    }

    const WorldRtPushConstants& push = constants.push;
    const WorldRtCameraHistoryGpuData& history = constants.camera_history;
    const bool realtime = rtxpt_realtime();
    renderer::rtxpt::RtxptFrameInput input{};
    input.cmd = cmd;
    // The strikes flashing now, as the paths take them.
    static renderer::frame::WorldRtBoltEmission bolts;
    const renderer::frame::WorldRtLightningFrame lightning = renderer::frame::world_rt_lightning_frame();
    renderer::frame::world_rt_bolt_emission(lightning.strikes, lightning.intensity_per_metre, bolts);
    std::copy(std::begin(lightning.colour), std::end(lightning.colour), std::begin(bolts.colour));
    input.bolts = &bolts;
    input.slot = slot;
    input.history_epoch = g_history_epoch;
    input.output = resources.radiance.view;
    if (realtime) {
        input.diffuse_albedo = resources.diffuse_albedo.view;
        input.specular_albedo = resources.specular_albedo.view;
        input.normal_roughness = resources.normal_roughness.view;
        input.motion_vectors = resources.motion_vector.view;
        input.linear_depth = resources.linear_depth.view;
        input.specular_motion_vectors = resources.specular_motion_vector.view;
        input.jitter[0] = history.current_jitter[0];
        input.jitter[1] = history.current_jitter[1];
        // The particle sheets' layer, its motion and its tiles' words. Words
        // a frame of another path tracer left undescribed all count as
        // showing a sheet, so the first frame writes the whole layer once;
        // the motion, which such frames never wrote, starts from no layout.
        // ProjectRain marks only touched tiles. Snow still walks the image,
        // so its tiles must also be reset on the first frame after snowfall.
        const auto& weather = history.visuals.weather;
        const bool falling = history.visuals.info[0] == 0 && weather.map[2] && weather.precipitation[0] > 0.0f
            && history.current_origin[1] < weather.layer[0] + weather.detail[1];
        const bool rain = falling && (weather.map[1] & 1);
        const bool snow = falling && (weather.map[1] & 2);
        const bool clear_sheet_tiles = !resources.sheet_tiles_ready || snow || resources.weather_transparency_dirty;
        if (!resources.sheet_tiles_ready) {
            VkImageMemoryBarrier2 motion{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            motion.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            motion.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            motion.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            motion.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            motion.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            motion.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            motion.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            motion.image = resources.transparency_motion.image;
            motion.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &motion;
            vkCmdPipelineBarrier2(cmd, &dependency);
        }
        if (clear_sheet_tiles || rain) {
            const VkDeviceSize header = renderer::frame::world_rt_sheet_tile_bytes(resources.radiance.width,
                resources.radiance.height);
            if (clear_sheet_tiles) vkCmdFillBuffer(cmd, resources.sheet_tiles.buffer, 0, header, 1u);
            if (rain) vkCmdFillBuffer(cmd, resources.sheet_tiles.buffer, header, VK_WHOLE_SIZE, 0u);
            VkBufferMemoryBarrier2 tiles{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            tiles.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            tiles.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            tiles.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
            tiles.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            tiles.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            tiles.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            tiles.buffer = resources.sheet_tiles.buffer;
            tiles.offset = 0;
            tiles.size = VK_WHOLE_SIZE;
            VkDependencyInfo tiles_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            tiles_dep.bufferMemoryBarrierCount = 1;
            tiles_dep.pBufferMemoryBarriers = &tiles;
            vkCmdPipelineBarrier2(cmd, &tiles_dep);
        }
        resources.weather_transparency_dirty = snow;
        input.transparency = resources.transparency.view;
        input.transparency_motion = resources.transparency_motion.view;
        input.sheet_tiles = resources.sheet_tiles.buffer;
        input.sheets_tlas = sheets_tlas;
        input.sheet_layers = static_cast<std::uint32_t>(history.visuals.quality[2]);
    }
    input.width = resources.radiance.width;
    input.height = resources.radiance.height;
    input.tlas = tlas.handle;
    input.section_table = section_table.buffer;
    input.section_table_range = section_table.range;
    input.section_rows = static_cast<std::uint32_t>(section_table.range / sizeof(renderer::scene::GpuSectionHitEntry));
    input.texture_set = texture_set;
    input.camera_history = resources.camera_history.buffer;
    input.camera_history_range = sizeof(WorldRtCameraHistoryGpuData);
    input.sky = &history.sky;
    for (int axis = 0; axis < 3; ++axis) {
        input.origin[axis] = push.camera_origin[axis];
        input.right[axis] = push.camera_right[axis];
        input.up[axis] = push.camera_up[axis];
        input.forward[axis] = push.camera_forward[axis];
    }
    // shaders/world_rt.rgen, cameraDirection: w the vertical field of view
    // (degrees) and the aspect.
    input.vertical_fov_radians = std::max(push.camera_forward[3], 1.0f) * 3.14159265358979f / 180.0f;
    input.aspect = std::max(push.camera_origin[3], 0.01f);
    std::memcpy(input.emitter_groups, history.emitter_groups.colours, sizeof(input.emitter_groups));
    const CameraWater water = camera_water(history.visuals);
    std::copy(water.absorption.begin(), water.absorption.end(), input.water_absorption);
    std::copy(water.scattering.begin(), water.scattering.end(), input.water_scattering);
    input.water_asymmetry = water.asymmetry;
    input.water_classes = std::span<const renderer::frame::WorldRtWaterClassGpuData>(history.visuals.water_classes,
        static_cast<std::size_t>(
            std::clamp(history.visuals.info[1], 0, static_cast<int>(renderer::frame::kWorldRtWaterClassSlots))));
    input.texture_ticks = frame_texture_ticks();
    input.material_features = g_material_features.load(std::memory_order_relaxed);
    input.camera_in_water = history.visuals.info[0] != 0;
    input.camera_in_ice = constants.camera_in_ice;
    std::copy(std::begin(constants.ambient_light), std::end(constants.ambient_light), input.ambient_light);
    input.fog = constants.fog;
    if (realtime) input.weather = &history.visuals.weather;
    // The lights the hands hold, where each hand holds it, and the
    // flashlight as the GLSL trace takes it (shaders/world_rt_integrator.glsl,
    // cameraLighting).
    for (int axis = 0; axis < 3; ++axis) {
        for (int hand = 0; hand < 2; ++hand) {
            input.hand_light_intensity[hand][axis] = constants.hand_light_intensity[hand][axis];
            input.hand_light_position[hand][axis] = constants.hand_light_position[hand][axis];
        }
        input.flashlight_intensity[axis] = history.flashlight_intensity[axis];
        input.flashlight_position[axis] = history.flashlight_position[axis];
        input.flashlight_direction[axis] = history.flashlight_direction[axis];
    }
    input.flashlight_cos_edge = history.flashlight_intensity[3];
    input.flashlight_cos_full = history.flashlight_direction[3];
    std::copy(std::begin(constants.hand_light_in_water), std::end(constants.hand_light_in_water),
        input.hand_light_in_water);
    input.flashlight_in_water = constants.flashlight_in_water;
    // The boats' water masks of this frame's entity packet.
    input.water_masks = &renderer::frame::world_rt_entity_water_masks();
    // The water's waves for the frame, and the wind and rain over them.
    {
        const FrameWaves frame = frame_waves();
        input.waves = frame.waves;
        input.wind = frame.wind;
        input.wind_heading = frame.heading;
        input.wave_rain = frame.rain;
    }
    input.wave_field = wave_field;
    input.water_surface = water_surface;
    // The exposure the frame is shown at, 0 before any was resolved.
    input.exposure = g_renderer_settings.exposure.mode == renderer::frame::WorldRtExposureMode::manual
        ? g_renderer_settings.exposure.key * std::exp2(
            renderer::frame::kWorldRtExposureEv100Offset - g_renderer_settings.exposure.manual_ev100)
        : g_world_rt_exposure.has_latest ? g_world_rt_exposure.latest.exposure : 0.0f;
    input.exposure_key = g_renderer_settings.exposure.key;
    input.texture_lod_bias = realtime ? constants.texture_lod_bias : 0.0f;
    g_texture_lod_bias.store(input.texture_lod_bias, std::memory_order_relaxed);
    // Real time as Spectra's RTXPT page sets it; reference mode with
    // SampleUIData's bounces (SampleUI.h) and the low-discrepancy sampler.
    input.settings = g_renderer_settings.rtxpt;
    if (!realtime) {
        input.settings.bounces = 20;
        input.settings.diffuse_bounces = 2;
        input.settings.low_discrepancy = true;
    }
    input.emitter_rows = g_rtxpt_emitter_rows;
    input.scene_revision = selection.revision();
#if RADSER2_GPU_COST
    input.gpu_cost = g_gpu_cost_frame;
#endif

    using renderer::frame::FrameGpuTimestamp;
    const bool timestamps = g_frame_gpu_timestamps.pool != VK_NULL_HANDLE
        && slot < g_frame_gpu_timestamps.slots.size();
    const auto stamp = [&](const FrameGpuTimestamp which) {
        renderer::frame::write_frame_gpu_timestamp(g_frame_gpu_timestamps, cmd, slot, which);
    };
    // The GLSL trace's clouds (frame/world_rt_frame_graph.h) in real time:
    // their volumes and the sky's map before RTXPT's passes, which see them
    // past the camera's own rays (shaders/rtxpt/minecraft_clouds.hlsli), and
    // their overlay over the radiance RTXPT leaves, which the camera's own
    // rays see them in. The passes leave their images readable by rays.
    // Each of them stamps its end. The frame's TLAS builds run beside the
    // sky's map.
    const renderer::frame::WorldRtFrameGraphRecordInfo graph_info =
        renderer::frame::build_world_rt_frame_graph_frame_record_info(graph);
    const bool clouds = realtime && renderer::frame::record_world_rt_clouds(graph_info);
    // Builds the clouds left unrecorded (reference mode, or a frame without
    // the cloud map or sky's map), alone, before their first readers: the
    // TLAS builds, the particle light's shadow rays
    // (shaders/world_rt_shadow_glass.rcall) and RTXPT's passes.
    if (graph.quad_blas_builds != nullptr
        && renderer::frame::world_rt_quad_blas_builds_pending(*graph.quad_blas_builds)) {
        const renderer::device::GpuLabel label(cmd, "Scene: entity and particle BLAS");
        renderer::frame::record_world_rt_quad_blas_builds(*graph.quad_blas_builds, cmd);
    }
    if (graph.tlas_builds != nullptr && renderer::frame::world_rt_tlas_builds_pending(*graph.tlas_builds)) {
        const renderer::device::GpuLabel label(cmd, "Scene: TLAS");
        renderer::frame::record_world_rt_tlas_builds(*graph.tlas_builds, cmd);
    }
    // The light at each particle sheet, from the trace's pass, which RTXPT's
    // sheets pass lights them by.
    if (clouds && sheets_tlas != VK_NULL_HANDLE) {
        (void)renderer::frame::record_world_rt_particle_light(graph_info);
    }
    if (clouds) {
        // The camera's clouds at High cloud quality, which RTXPT marches
        // beside SHaRC's training for the overlay to lay; and the next
        // frame's sky cube, which this records beside the overlay's launch.
        input.cloud_march = renderer::frame::world_rt_cloud_march(graph_info);
        input.sky_cube_later = renderer::frame::world_rt_overlay_recordable(graph_info);
        if (graph.clouds) {
            renderer::rtxpt::RtxptClouds& made = input.clouds;
            made.shadow = g_world_rt_clouds.shadow.view;
            made.far_shadow = g_world_rt_clouds.far_shadow.view;
            made.environment = g_world_rt_clouds.environment.view;
            made.environment_height = g_world_rt_clouds.environment_height.view;
            made.clamp_sampler = g_world_rt_clouds.clamp_sampler;
            made.environment_sampler = g_world_rt_clouds.environment_sampler;
            // The camera's own clouds as the last submitted frame left them,
            // where they hold this render's (High cloud quality).
            made.view = g_world_rt_clouds.view_states[g_world_rt_clouds.view_latest].view;
            made.view_depth = g_world_rt_clouds.view_state_depths[g_world_rt_clouds.view_latest].view;
            if (!graph.cloud_shadow_parts.reset_view && g_world_rt_clouds.view_laid_out && g_world_rt_clouds.view_width == input.width
                && g_world_rt_clouds.view_height == input.height && input.width > 0 && input.height > 0) {
                made.view_extent[0] = static_cast<float>(input.width) / static_cast<float>(renderer::frame::kWorldRtCloudViewWidth);
                made.view_extent[1] =
                    static_cast<float>(input.height) / static_cast<float>(renderer::frame::kWorldRtCloudViewHeight);
            }
            made.data = &history.visuals.clouds;
            // The sky's map is made whole the first time and without a frame
            // before (record_cloud_environment), else by parts.
            made.previous = graph.camera_history && !graph.cloud_noise_pending;
            made.environment_parts = made.previous ? graph.cloud_shadow_parts.environment : 1u;
            for (int axis = 0; axis < 3; ++axis) {
                made.previous_origin[axis] = history.previous_origin[axis];
            }
        }
    } else {
        for (const FrameGpuTimestamp which : {FrameGpuTimestamp::TraceBegin, FrameGpuTimestamp::CloudMapEnd,
                 FrameGpuTimestamp::CloudShadowEnd, FrameGpuTimestamp::CloudsEnd}) {
            stamp(which);
        }
    }
    for (const FrameGpuTimestamp which : {FrameGpuTimestamp::AirEnd, FrameGpuTimestamp::CacheEnd,
             FrameGpuTimestamp::ParticlesEnd}) {
        stamp(which);
    }
    constexpr std::array<FrameGpuTimestamp, 3> kPassEnds{
        FrameGpuTimestamp::RtxptBuildEnd, FrameGpuTimestamp::RtxptCacheEnd, FrameGpuTimestamp::RtxptFillEnd};
    if (timestamps) {
        input.timestamp_pool = g_frame_gpu_timestamps.pool;
        for (std::size_t pass = 0; pass < kPassEnds.size(); ++pass) {
            input.pass_end_queries[pass] = renderer::frame::frame_gpu_timestamp_query(slot, kPassEnds[pass]);
        }
        input.water_map_queries[0] = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::WaterMapBegin);
        input.water_map_queries[1] = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::WaterMapEnd);
        input.water_light_query = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::WaterLightEnd);
        input.rain_queries[0] = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::RainBegin);
        input.rain_queries[1] = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::RainEnd);
        input.rays_end_queries[0] = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::ReflectionBegin);
        input.rays_end_queries[1] = renderer::frame::frame_gpu_timestamp_query(slot, FrameGpuTimestamp::PathsEnd);
    }
    bool bake_retire_submitted = false;
    if (g_frame_submit_context.frame_retire_timeline != VK_NULL_HANDLE) {
        input.bake_retire_semaphore = g_frame_submit_context.frame_retire_timeline;
        input.bake_retire_value = g_frame_submit_context.next_frame_retire_signal_value + 1;
        input.bake_retire_submitted = &bake_retire_submitted;
    }
    // The bake reads the emitters the build queue wrote, as the frame does.
    input.bake_waits = g_frame_build_waits;
    const auto advance_bake_retire = [&] {
        if (bake_retire_submitted) {
            g_frame_submit_context.next_frame_retire_signal_value = input.bake_retire_value;
            g_frame_submit_context.last_submitted_frame_retire_signal_value = input.bake_retire_value;
            bake_retire_submitted = false;
        }
    };
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    const auto record_started = std::chrono::steady_clock::now();
    renderer::rtxpt::RtxptFrameResult traced{};
    try {
        traced = g_rtxpt_frame.record(runtime, input);
    } catch (...) {
        advance_bake_retire();
        throw;
    }
    advance_bake_retire();
    g_rtxpt_record_micros = {elapsed_micros(record_started), traced.bake_micros, traced.bake_lights_micros,
        traced.bake_submit_micros, traced.bake_steps_micros};
    if (traced.traced) {
        g_cpu_frames.bake.push_back(traced.bake_micros);
        g_cpu_frames.bake_lights.push_back(traced.bake_lights_micros);
    }
    if (!traced.traced) {
        stamp(FrameGpuTimestamp::WaterMapBegin);
        stamp(FrameGpuTimestamp::WaterMapEnd);
        stamp(FrameGpuTimestamp::WaterLightEnd);
        stamp(FrameGpuTimestamp::RainBegin);
        stamp(FrameGpuTimestamp::RainEnd);
        for (const FrameGpuTimestamp which : kPassEnds) {
            stamp(which);
        }
        stamp(FrameGpuTimestamp::ReflectionBegin);
        stamp(FrameGpuTimestamp::PathsEnd);
    }
    // The clouds over the view, over the radiance RTXPT left with each
    // pixel's first hit in its alpha (shaders/rtxpt/minecraft_denoising_guides.hlsl);
    // at High cloud quality from the samples RTXPT marched
    // (input.cloud_march), and their view then holds this frame's. The next
    // frame's sky cube RTXPT left (input.sky_cube_later) beside their launch,
    // with no barrier or stamp between them, after their barrier, which
    // holds the guides' reads of this frame's cube; should their barrier not
    // be recorded, after RTXPT's last, which holds them too.
    const bool overlaid = clouds && traced.traced && renderer::frame::record_world_rt_overlay_barrier(graph_info);
    if (!overlaid) {
        stamp(FrameGpuTimestamp::OverlayCloudsEnd);
    }
    g_rtxpt_frame.record_sky_cube(input);
    if (overlaid) {
        renderer::frame::record_world_rt_overlay(graph_info);
        if (graph_info.cloud_view.quarter) {
            g_world_rt_clouds.view_recorded_width = graph_info.radiance.width;
            g_world_rt_clouds.view_recorded_height = graph_info.radiance.height;
        }
    }
    stamp(FrameGpuTimestamp::TraceEnd);
#if RADSER2_GPU_COST
    renderer::diag::gpu_cost_end(cmd);
#endif
    if (g_frame_index % 600 == 0) {
        const renderer::diag::CountersSnapshot::RtxptCounters& counts = g_rtxpt_frame.counts();
        log_line("RTXPT_FRAME frames=" + std::to_string(counts.frames)
            + " skipped=" + std::to_string(counts.frames_skipped)
            + " restarts=" + std::to_string(counts.restarts)
            + " nonFiniteSamples=" + std::to_string(counts.non_finite_samples)
            + " lightOverflows=" + std::to_string(counts.light_overflows)
            + " samples=" + std::to_string(counts.samples)
            + " emitterRows=" + std::to_string(counts.emitter_rows)
            + " lights=" + std::to_string(counts.lights)
            + " lightsWanted=" + std::to_string(counts.lights_wanted)
            + " rowsOverLights=" + std::to_string(counts.rows_over_lights)
            + " rowsOverTasks=" + std::to_string(counts.rows_over_tasks)
            + " rowsOverIndex=" + std::to_string(counts.rows_over_index)
            + " nearestLeftOut=" + std::to_string(static_cast<int>(counts.nearest_left_out))
            + " rowsMerged=" + std::to_string(counts.rows_merged)
            + " lightsUnmerged=" + std::to_string(counts.lights_unmerged)
            + " extent=" + std::to_string(input.width) + "x" + std::to_string(input.height));
        // The any-hit census, per frame since start, by pass: translucent
        // section quads/emitter cards/cut-outs/layers.
        if (counts.any_hit_frames > 0) {
            std::string line = "RTXPT_ANY_HITS frames=" + std::to_string(counts.any_hit_frames);
            constexpr const char* kPasses[] = {"build", "fill", "sharc", "reference", "water"};
            for (std::size_t pass = 0; pass < 5; ++pass) {
                line += std::string(" ") + kPasses[pass] + "=";
                for (std::size_t kind = 0; kind < 4; ++kind) {
                    line += (kind == 0 ? "" : "/")
                        + std::to_string(counts.any_hits[pass][kind] / counts.any_hit_frames);
                }
            }
            log_line(line);
        }
    }
    renderer::frame::WorldRtFrameGraphRecordResult result{};
    result.trace_rays_called = traced.traced;
    return result;
}

// Records the frame from its one selection: the TLAS, the section table and
// the lights pass all follow `frame_selection`, so the three agree. The
// frame's entities add one instance and one row to the first two.
bool record_world_rt_frame(
    VkCommandBuffer cmd,
    uint32_t image_index,
    renderer::frame::WorldRtTlas& frame_tlas,
    const std::uint32_t frame_submit_slot_index,
    const renderer::scene::SceneFrameRoot& frame_root,
    renderer::frame::WorldRtSceneSelection& frame_selection,
    const renderer::frame::WorldRtEntityFrame& frame_entities,
    const renderer::frame::WorldRtParticleFrame& frame_particles,
    const AppliedSceneChanges& applied_scene_changes,
    bool& command_buffer_open,
    const renderer::frame::WorldRtPipelineFrameResult& prepared_pipeline_frame,
    PreparedPresentTraceFrameResources& prepared_frame_resources,
    const renderer::frame::WorldRtPreparedFrameConstantsFrame& prepared_frame_constants) {
    if (g_frame_content_mode == "WORLD"
        && (!g_render_frame_camera_available || g_present_camera_source != "render-frame-minecraft")) {
        g_present_trace_last_error = "world-render-frame-camera-missing";
        throw std::runtime_error(g_present_trace_last_error);
    }

    const auto frame_record_started = std::chrono::steady_clock::now();
    std::uint64_t selection_micros = 0;
    std::uint64_t lighting_micros = 0;
    std::uint64_t pipeline_micros = 0;
    std::uint64_t resources_micros = 0;
    std::uint64_t tlas_micros = 0;
    std::uint64_t descriptors_micros = 0;
    std::uint64_t constants_micros = 0;
    std::uint64_t graph_micros = 0;
    // The graph's parts: the trace's commands, Ray Reconstruction's and the
    // present pass's.
    std::uint64_t trace_record_micros = 0;
    std::uint64_t rr_record_micros = 0;
    std::uint64_t present_record_micros = 0;
    // Before the TLAS: the entities' and particles' quads, the water's waves
    // and surface, Ultra relief's passes and the section table.
    std::uint64_t quads_record_micros = 0;
    std::uint64_t water_record_micros = 0;
    std::uint64_t relief_record_micros = 0;
    std::uint64_t table_record_micros = 0;
    std::uint64_t unused_stage_max_micros = 0;
    selection_micros = applied_scene_changes.micros;
    unused_stage_max_micros = std::max(unused_stage_max_micros, selection_micros);

    if (!prepared_frame_resources.acquired) {
        throw std::runtime_error("world-rt-frame-resources-not-prepared");
    }
    renderer::frame::WorldRtFrameResourceLease frame_resource_lease =
        std::move(prepared_frame_resources.lease);
    WorldRtFrameResources& frame_resources = frame_resource_lease.resources();
    const WorldRtFrameResourceToken frame_resource_token =
        frame_resource_lease.token();
    renderer::frame::WorldRtDescriptorCache* frame_descriptor_cache =
        frame_resource_lease.descriptor_cache();
    prepared_frame_resources = {};
    if (frame_descriptor_cache == nullptr) {
        renderer::device::GpuRuntimeContext context = gpu_runtime_context();
        renderer::frame::release_and_destroy_world_rt_frame_resources_after_record_failure(
            context,
            frame_resource_lease);
        throw std::runtime_error("world-rt-frame-resource-descriptor-slot-missing");
    }
    const renderer::frame::WorldRtPipelineFrameResult& pipeline_frame =
        prepared_pipeline_frame;
    const char* failure_stage = "world-rt-frame";
    try {
        failure_stage = "world-rt-command-buffer";
        if (!command_buffer_open) {
            begin_world_rt_command_buffer(cmd);
            command_buffer_open = true;
        }
        renderer::frame::begin_frame_gpu_timestamps(
            g_frame_gpu_timestamps,
            g_device_context.device,
            cmd,
            frame_submit_slot_index,
            g_world_frames.begun.load(std::memory_order_relaxed));
        log_gpu_passes_each_second();

        // The frame's entities and particles: their texture uploads, copies
        // and BLAS builds, before the section table names their rows and the
        // TLAS their instances. What cannot be recorded is omitted.
        failure_stage = "world-rt-entities";
        const auto stamp = [&](const renderer::frame::FrameGpuTimestamp which) {
            renderer::frame::write_frame_gpu_timestamp(g_frame_gpu_timestamps, cmd, frame_submit_slot_index, which);
        };
        stamp(renderer::frame::FrameGpuTimestamp::QuadUploadsBegin);
        const auto quads_started = std::chrono::steady_clock::now();
        const renderer::frame::WorldRtTlasDevice tlas_device = world_rt_tlas_device();
        renderer::frame::WorldRtFrameInstances frame_instances{};
        // Their texture uploads; their quad BLAS builds are deferred into the
        // cloud map pass (record_world_rt_clouds) in real time, else recorded
        // alone before the TLAS builds (record_rtxpt_frame).
        renderer::frame::WorldRtQuadBlasBuilds quad_builds{};
        quad_builds.cmd_build = tlas_device.cmd_build_acceleration_structures;
        renderer::device::begin_gpu_label(cmd, "Scene: entity and particle uploads");
        // The entities' instances (theirs and the camera's hands'), then the
        // particles'.
        renderer::frame::record_world_rt_entities(frame_submit_slot_index, cmd, frame_instances, quad_builds);
        const std::uint32_t entity_instances = frame_instances.count;
        const bool entities_traced = entity_instances > 0;
        renderer::frame::record_world_rt_particles(frame_submit_slot_index, cmd, frame_instances, quad_builds);
        const bool particles_traced = frame_instances.count > entity_instances;
        renderer::device::end_gpu_label(cmd);
        stamp(renderer::frame::FrameGpuTimestamp::QuadUploadsEnd);
        stamp(renderer::frame::FrameGpuTimestamp::QuadBlasesBuilt);
        quads_record_micros = elapsed_micros(quads_started);
        // RTXPT's field of waves, then the water surface about the camera,
        // moved with them, before the TLAS takes it.
        const auto water_started = std::chrono::steady_clock::now();
        failure_stage = "world-rt-water-waves";
        renderer::device::begin_gpu_label(cmd, "Water: waves");
        const renderer::rtxpt::WaterWaveView wave_field = record_water_waves(cmd);
        renderer::device::end_gpu_label(cmd);
        failure_stage = "world-rt-water-surface";
        renderer::device::begin_gpu_label(cmd, "Water: surface");
        const renderer::rtxpt::WaterSurfaceView water_surface =
            record_water_surface(tlas_device, cmd, frame_instances, wave_field);
        renderer::device::end_gpu_label(cmd);
        water_record_micros = elapsed_micros(water_started);
        if (frame_instances.count > 0) {
            frame_instances.key = ++g_frame_instance_build_key;
        }
        // Ultra's carved sections: their passes, and the instances and rows
        // of those built that the section table and the TLAS take from the
        // selection.
        failure_stage = "world-rt-relief-surface";
        const auto relief_started = std::chrono::steady_clock::now();
        renderer::device::begin_gpu_label(cmd, "Relief: carved blocks");
        record_relief_surface(tlas_device, cmd, frame_submit_slot_index, frame_selection);
        renderer::device::end_gpu_label(cmd);
        relief_record_micros = elapsed_micros(relief_started);

        // The submit slot is idle (acquire proved it), so its section table
        // takes the rows that changed since the slot's previous frame.
        failure_stage = "world-rt-section-table";
        const auto table_started = std::chrono::steady_clock::now();
        renderer::device::GpuRuntimeContext section_table_runtime = gpu_runtime_context();
        const renderer::frame::WorldRtSectionTableWrite section_table =
            renderer::frame::write_world_rt_section_table(
                section_table_runtime,
                g_world_rt_section_tables.at(frame_submit_slot_index),
                frame_selection,
                frame_instances,
                g_world_rt_section_table_generation);
        table_record_micros = elapsed_micros(table_started);

        const TraceSceneExtent frame_extent = trace_scene_extent(
            frame_selection,
            entities_traced ? &frame_entities : nullptr,
            particles_traced ? &frame_particles : nullptr);
        const int frame_quad_count = frame_extent.quad_count;
        const renderer::frame::WorldRtFrameBounds frame_bounds = frame_extent.bounds;
        const std::uint32_t frame_instance_count =
            frame_selection.instance_count() + frame_instances.count;

        // The trace runs at its images' extent R, which beginFrame picked
        // before it acquired them; a host ring recreated since changes the
        // next frame's.
        const uint32_t width = frame_resources.radiance.width;
        const uint32_t height = frame_resources.radiance.height;
        const renderer::frame::WorldRtTemporalHistoryKey temporal_history_key =
            present_trace_history_key(width, height);
        failure_stage = "world-rt-images";
        const auto resources_started = std::chrono::steady_clock::now();
        note_stage_elapsed(
            resources_micros,
            unused_stage_max_micros,
            resources_started);

        // The slot's TLAS takes the instances that changed since its previous
        // frame and is rebuilt in place when the selection moved on. Here its
        // build, and the particle sheets' own, are only described, for the
        // frame's descriptors to name the structures; the frame records them
        // later, beside the sky's map in real time (record_world_rt_clouds),
        // else alone before any pass reads them (record_rtxpt_frame). The
        // TLAS's stamps still end the entities' span and begin the one before
        // the trace.
        failure_stage = "world-rt-tlas";
        const auto tlas_started = std::chrono::steady_clock::now();
        renderer::frame::write_frame_gpu_timestamp(
            g_frame_gpu_timestamps,
            cmd,
            frame_submit_slot_index,
            renderer::frame::FrameGpuTimestamp::TlasBegin);
        renderer::frame::WorldRtTlasBuilds tlas_builds{};
        const renderer::frame::WorldRtTlasRecord tlas_record =
            renderer::frame::prepare_world_rt_tlas(
                tlas_device,
                frame_tlas,
                frame_selection,
                frame_instances,
                tlas_builds,
                g_world_rt_tlas_allocation_generation);
        // RTXPT's real time: the particle sheets' own TLAS, beside the frame's,
        // which its sheets pass meets them in.
        const VkAccelerationStructureKHR sheets_tlas = rtxpt_realtime() && particles_traced
            ? renderer::frame::prepare_world_rt_particle_sheets_tlas(tlas_device, frame_submit_slot_index, tlas_builds)
            : VK_NULL_HANDLE;
        renderer::frame::write_frame_gpu_timestamp(
            g_frame_gpu_timestamps,
            cmd,
            frame_submit_slot_index,
            renderer::frame::FrameGpuTimestamp::TlasEnd);
        std::shared_ptr<renderer::frame::WorldRtTlasGpuBindingSnapshot> tlas_binding =
            reusable_binding_snapshot(g_world_rt_tlas_bindings.at(frame_submit_slot_index));
        tlas_binding->allocation_generation = frame_tlas.allocation_generation;
        tlas_binding->content_generation = frame_selection.revision();
        tlas_binding->world_generation = frame_root.generations.world_generation;
        tlas_binding->dimension_id_hash = frame_root.generations.dimension_id_hash;
        tlas_binding->resource_generation = frame_root.generations.resource_generation;
        tlas_binding->selection_revision = frame_selection.revision();
        tlas_binding->instance_count = frame_instance_count;
        tlas_binding->handle = frame_tlas.handle;
        tlas_binding->address = frame_tlas.address;
        const std::shared_ptr<const renderer::frame::WorldRtTlasGpuBindingSnapshot>
            tlas_binding_snapshot = std::move(tlas_binding);
        note_stage_elapsed(
            tlas_micros,
            unused_stage_max_micros,
            tlas_started);

        // The light tree's top over the selected sections that hold lights,
        // from which the path tracer descends into each section's own tree.
        failure_stage = "world-rt-lights";
        const auto lighting_started = std::chrono::steady_clock::now();
        renderer::device::GpuRuntimeContext lights_runtime = gpu_runtime_context();
        const renderer::frame::WorldRtLightSlot& light_slot =
            renderer::frame::update_world_rt_lights(
                lights_runtime,
                g_world_rt_lights_pass,
                frame_submit_slot_index,
                frame_selection);
        std::shared_ptr<renderer::frame::WorldRtLightingGpuBindingSnapshot> lighting_binding =
            reusable_binding_snapshot(g_world_rt_lighting_bindings.at(frame_submit_slot_index));
        lighting_binding->allocation_generation = light_slot.generation;
        lighting_binding->world_generation = frame_root.generations.world_generation;
        lighting_binding->dimension_id_hash = frame_root.generations.dimension_id_hash;
        lighting_binding->resource_generation = frame_root.generations.resource_generation;
        lighting_binding->selection_revision = frame_selection.revision();
        lighting_binding->light_tree = light_slot.tree.buffer;
        const std::shared_ptr<const renderer::frame::WorldRtLightingGpuBindingSnapshot>
            lighting_binding_snapshot = std::move(lighting_binding);
        note_stage_elapsed(
            lighting_micros,
            unused_stage_max_micros,
            lighting_started);

        failure_stage = "world-rt-descriptors";
        const auto descriptors_started = std::chrono::steady_clock::now();
        renderer::frame::WorldRtDescriptorFrameRequest descriptor_frame_request{};
        descriptor_frame_request.backend = world_rt_descriptor_backend_context();
        descriptor_frame_request.cache = frame_descriptor_cache;
        descriptor_frame_request.layout = pipeline_frame.descriptor_set_layout;
        const renderer::frame::WorldRtDescriptorRootSnapshot descriptor_root =
            renderer::scene::build_scene_frame_descriptor_root(
                frame_root,
                section_table.buffer,
                section_table.range,
                section_table.generation,
                lighting_binding_snapshot,
                tlas_binding_snapshot);
        descriptor_frame_request.descriptor_root = &descriptor_root;
        descriptor_frame_request.frame_resource_lease = &frame_resource_lease;
        descriptor_frame_request.camera_history_range = sizeof(WorldRtCameraHistoryGpuData);
        descriptor_frame_request.volumes = renderer::frame::WorldRtDescriptorVolumes{
            g_world_rt_clouds.noise.view,
            g_world_rt_clouds.high_noise.view,
            g_world_rt_clouds.high_noise_base_view,
            g_world_rt_clouds.shadow.view,
            g_world_rt_clouds.environment.view,
            g_world_rt_clouds.far_shadow.view,
            g_world_rt_clouds.environment_height.view,
            g_world_rt_clouds.map.view,
            g_world_rt_clouds.view_samples.view,
            g_world_rt_clouds.view_sample_depths.view,
            g_world_rt_clouds.view_states[g_world_rt_clouds.view_latest].view,
            g_world_rt_clouds.view_state_depths[g_world_rt_clouds.view_latest].view,
            g_world_rt_clouds.view_states[g_world_rt_clouds.view_latest ^ 1u].view,
            g_world_rt_clouds.view_state_depths[g_world_rt_clouds.view_latest ^ 1u].view,
            g_world_rt_clouds.repeat_sampler,
            g_world_rt_clouds.clamp_sampler,
            g_world_rt_clouds.environment_sampler,
            g_world_rt_clouds.high_noise_sampler,
            g_world_rt_clouds.generation,
            g_world_rt_clouds.view_latest};
        const renderer::frame::WorldRtDescriptorFrameResult descriptor_frame =
            renderer::frame::resolve_world_rt_descriptor_frame(descriptor_frame_request);
        if (!(descriptor_frame.root_identity == descriptor_root.identity)
            || !descriptor_frame.resource_token.valid
            || descriptor_frame.resource_token.slot_index
                != frame_resource_token.slot_index
            || descriptor_frame.resource_token.slot_generation
                != frame_resource_token.slot_generation
            || descriptor_frame.resource_token.owner_identity
                != frame_resource_token.owner_identity) {
            throw std::runtime_error(
                "world-rt-descriptor-root-or-resource-generation-mismatch");
        }
        note_stage_elapsed(
            descriptors_micros,
            unused_stage_max_micros,
            descriptors_started);

        const auto constants_started = std::chrono::steady_clock::now();
        renderer::frame::WorldRtTemporalFrameState frame_temporal_state =
            g_world_rt_temporal_frame_state;
        renderer::frame::WorldRtFrameConstantsFrameResult constants_frame{};
        bool camera_history_uploaded = false;
        if (renderer::frame::world_rt_prepared_frame_constants_match(
                prepared_frame_constants,
                frame_selection.revision(),
                frame_quad_count,
                width,
                height,
                temporal_history_key,
                frame_texture_ticks(),
                0,
                0,
                frame_extent.instance_base_count)) {
            constants_frame = prepared_frame_constants.frame;
            frame_temporal_state = prepared_frame_constants.temporal_after;
            camera_history_uploaded = prepared_frame_constants.camera_history_uploaded;
        } else {
            constants_frame = renderer::frame::prepare_world_rt_frame_constants_frame(
                present_trace_frame_constants_input(
                    &frame_temporal_state,
                    frame_bounds,
                    width,
                    height,
                    0,
                    0,
                    temporal_history_key,
                    frame_texture_ticks(),
                    frame_quad_count,
                    frame_extent.instance_base_count));
        }
        renderer::frame::WorldRtPreparedFrameConstants& frame_constants =
            constants_frame.prepared;
        g_sky_omission_counts.without_dataset += frame_constants.sky_omissions.dataset ? 1u : 0u;
        g_sky_omission_counts.without_day_time += frame_constants.sky_omissions.day_time ? 1u : 0u;
        const WorldRtCameraConfig& camera = frame_constants.camera;
        const WorldRtPushConstants& push = frame_constants.push;
        const std::uint64_t world_generation = g_world_session_generation.load();
        if (g_world_in_game && g_world_rt_camera_debug_generation != world_generation) {
            g_world_rt_camera_debug_generation = world_generation;
            log_line(
                "NATIVE_RENDERER_WORLD_RT_CAMERA"
                " worldGeneration=" + std::to_string(world_generation)
                + " frame=" + std::to_string(g_frame_index)
                + " position=" + std::to_string(camera.position[0])
                + "," + std::to_string(camera.position[1])
                + "," + std::to_string(camera.position[2])
                + " fov=" + std::to_string(camera.fov_degrees)
                + " aspect=" + std::to_string(camera.aspect_ratio)
                + " forward=" + std::to_string(push.camera_forward[0])
                + "," + std::to_string(push.camera_forward[1])
                + "," + std::to_string(push.camera_forward[2])
                + " bounds=" + std::to_string(frame_bounds.min_x)
                + "," + std::to_string(frame_bounds.min_y)
                + "," + std::to_string(frame_bounds.min_z)
                + ".." + std::to_string(frame_bounds.max_x)
                + "," + std::to_string(frame_bounds.max_y)
                + "," + std::to_string(frame_bounds.max_z));
        }
        if (!camera_history_uploaded) {
            upload_host_visible(
                frame_resources.camera_history,
                &frame_constants.camera_history,
                sizeof(frame_constants.camera_history));
        }
#if RADSER2_GPU_COST
        // Dev builds: the cells this frame's passes add their cycles to
        // (diag/gpu_cost.h), for the GLSL passes in the slot's history and for
        // RTXPT's in its constants (record_rtxpt).
        {
            renderer::device::GpuRuntimeContext cost_runtime = gpu_runtime_context();
            g_gpu_cost_frame = renderer::diag::gpu_cost_begin(
                cost_runtime, cmd, width, height, completed_frame_retire_timeline_value());
            const std::uint32_t cost[4] = {static_cast<std::uint32_t>(g_gpu_cost_frame),
                static_cast<std::uint32_t>(g_gpu_cost_frame >> 32), g_gpu_cost_frame != 0 ? width | height << 16 : 0u,
                0u};
            if (frame_resources.camera_history.mapped != nullptr) {
                std::memcpy(static_cast<std::uint8_t*>(frame_resources.camera_history.mapped)
                        + offsetof(WorldRtCameraHistoryGpuData, gpu_cost),
                    cost, sizeof(cost));
            }
        }
#endif
        // RTXPT's real time draws the particle sheets into Ray
        // Reconstruction's transparency layer (shaders/rtxpt/
        // minecraft_particle_sheets.hlsl); its reference shows them in its
        // trace. Should Ray Reconstruction then not run, the present lays the
        // layer over the bare trace.
        const bool transparency_drawn = rtxpt_realtime();
        {
            const std::int32_t transparency_layer = transparency_drawn ? 1 : 0;
            if (frame_resources.camera_history.mapped != nullptr) {
                std::memcpy(
                    static_cast<std::uint8_t*>(frame_resources.camera_history.mapped)
                        + offsetof(WorldRtCameraHistoryGpuData, visuals)
                        + offsetof(renderer::frame::WorldRtVisualsGpuData, info)
                        + 2 * sizeof(std::int32_t),
                    &transparency_layer,
                    sizeof(transparency_layer));
            }
        }
        // The frame's precipitation map, its changed tiles copied in before
        // the trace (frame/world_rt_weather.h); without it the trace reads
        // none.
        {
            renderer::frame::WorldRtWeatherGpuData& weather = frame_constants.camera_history.visuals.weather;
            const VkDeviceAddress map = renderer::frame::record_world_rt_weather(frame_submit_slot_index, cmd);
            if (map == 0) {
                weather.map[2] = 0;
            }
            weather.map_address[0] = static_cast<std::uint32_t>(map);
            weather.map_address[1] = static_cast<std::uint32_t>(map >> 32);
            if (frame_resources.camera_history.mapped != nullptr) {
                std::memcpy(
                    static_cast<std::uint8_t*>(frame_resources.camera_history.mapped)
                        + offsetof(WorldRtCameraHistoryGpuData, visuals)
                        + offsetof(renderer::frame::WorldRtVisualsGpuData, weather)
                        + offsetof(renderer::frame::WorldRtWeatherGpuData, map),
                    reinterpret_cast<const std::uint8_t*>(&weather)
                        + offsetof(renderer::frame::WorldRtWeatherGpuData, map),
                    sizeof(weather.map) + sizeof(weather.map_address));
            }
        }
        note_stage_elapsed(
            constants_micros,
            unused_stage_max_micros,
            constants_started);

        // Auto exposure: clear this slot's histogram for the frame's meter; a
        // world transition resets the adaptation, and so does each frame of a
        // load's warm-up, so that the eye opens on what the frames settled to and
        // not on the first, whose radiance cache was empty.
        failure_stage = "world-rt-exposure";
        if (g_world_warming.load(std::memory_order_relaxed)) {
            ++g_eye_epoch;
        }
        const renderer::frame::WorldRtExposureFrame exposure_frame = renderer::frame::begin_world_rt_exposure(
            g_world_rt_exposure,
            frame_submit_slot_index,
            cmd,
            std::chrono::steady_clock::now(),
            g_history_epoch,
            g_eye_epoch);

        const auto graph_started = std::chrono::steady_clock::now();
        renderer::present::SwapchainImageState& target_image =
            g_present_context.swapchain_images[image_index];
        renderer::frame::WorldRtFrameGraphFrameInput frame_graph_input{};
        frame_graph_input.command_buffer = cmd;
        frame_graph_input.command_buffer_already_begun = true;
        frame_graph_input.leave_command_buffer_open = true;
        frame_graph_input.pipeline_frame = &pipeline_frame;
        frame_graph_input.descriptor_set = descriptor_frame.set;
        frame_graph_input.texture_set =
            g_texture_uploads != nullptr ? g_texture_uploads->heap().set() : VK_NULL_HANDLE;
        frame_graph_input.cmd_trace_rays = g_vkCmdTraceRaysKHR;
        if (g_frame_gpu_timestamps.pool != VK_NULL_HANDLE
            && frame_submit_slot_index < g_frame_gpu_timestamps.slots.size()) {
            using renderer::frame::FrameGpuTimestamp;
            const auto query = [&](FrameGpuTimestamp which) {
                return renderer::frame::frame_gpu_timestamp_query(frame_submit_slot_index, which);
            };
            frame_graph_input.trace_timestamps = renderer::frame::WorldRtFrameGraphTraceTimestamps{
                g_frame_gpu_timestamps.pool,
                query(FrameGpuTimestamp::TraceBegin),
                query(FrameGpuTimestamp::CloudsEnd),
                query(FrameGpuTimestamp::AirEnd),
                query(FrameGpuTimestamp::CacheEnd),
                query(FrameGpuTimestamp::ParticlesEnd),
                query(FrameGpuTimestamp::PathsEnd),
                query(FrameGpuTimestamp::TraceEnd),
                query(FrameGpuTimestamp::CloudMapEnd),
                query(FrameGpuTimestamp::CloudShadowEnd),
                query(FrameGpuTimestamp::ReflectionBegin),
                query(FrameGpuTimestamp::OverlayCloudsEnd)};
        }
        // The converged reference traces whole paths, which the radiance
        // cache would bias, and shows their mean instead of Ray
        // Reconstruction's output; a new request starts a new mean. Its
        // vertices draw more light candidates, to converge in fewer frames.
        const bool reference = g_reference_requested.load(std::memory_order_acquire);
        renderer::frame::begin_world_rt_reference_frame(g_world_rt_reference);
        g_reference_begun_frame = g_frame_index;
        renderer::frame::run_world_rt_reference(g_world_rt_reference, reference);
        WorldRtPushConstants trace_push = push;
        frame_graph_input.resources = &frame_resources;
        frame_graph_input.push_constants = &trace_push;
        frame_graph_input.push_constants_size = sizeof(trace_push);
        frame_graph_input.push_constant_stages =
            VK_SHADER_STAGE_RAYGEN_BIT_KHR
            | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR
            | VK_SHADER_STAGE_ANY_HIT_BIT_KHR
            | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
        frame_graph_input.particle_sheets = particles_traced
            ? renderer::frame::world_rt_particle_sheets(frame_submit_slot_index)
            : 0u;
        frame_graph_input.cloud_noise = g_world_rt_clouds.noise.image;
        frame_graph_input.cloud_high_noise = g_world_rt_clouds.high_noise.image;
        frame_graph_input.cloud_shadow = g_world_rt_clouds.shadow.image;
        frame_graph_input.cloud_far_shadow = g_world_rt_clouds.far_shadow.image;
        frame_graph_input.cloud_map = g_world_rt_clouds.map.image;
        frame_graph_input.cloud_environment = g_world_rt_clouds.environment.image;
        frame_graph_input.cloud_environment_height = g_world_rt_clouds.environment_height.image;
        frame_graph_input.cloud_view = renderer::frame::WorldRtCloudViewImages{
            g_world_rt_clouds.view_samples.image,
            g_world_rt_clouds.view_sample_depths.image,
            g_world_rt_clouds.view_states[g_world_rt_clouds.view_latest].image,
            g_world_rt_clouds.view_state_depths[g_world_rt_clouds.view_latest].image,
            g_world_rt_clouds.view_states[g_world_rt_clouds.view_latest ^ 1u].image,
            g_world_rt_clouds.view_state_depths[g_world_rt_clouds.view_latest ^ 1u].image,
            cloud_view_quarter(frame_resources.radiance.width, frame_resources.radiance.height),
            g_world_rt_clouds.view_laid_out};
        frame_graph_input.cloud_noise_pending = !g_world_rt_clouds.noise_made;
        frame_graph_input.camera_history =
            frame_constants.camera_history.flags[0] != 0 && g_cloud_environment_made;
        // RTXPT's real-time frames make the sky's map; its reference mode's
        // none.
        if (rtxpt_realtime()) {
            g_cloud_environment_made = true;
        }
        frame_graph_input.clouds = frame_constants.camera_history.visuals.clouds.optics2[3] > 0.5f;
        {
            // The parts the clouds' maps are made by (plan_world_rt_cloud_shadow).
            float body[3]{0.0f, 1.0f, 0.0f};
            bool by_sun = true;
            renderer::frame::world_rt_cloud_body(frame_constants.camera_history.sky, body, by_sun);
            // A bolt's flash in the deck, and its flash over the whole sky
            // (world_rt_sky.cpp), which lights the clouds.
            const float flash = std::max(frame_constants.camera_history.visuals.weather.lightning[3],
                frame_constants.camera_history.sky.flash[2]);
            frame_graph_input.cloud_shadow_parts = renderer::frame::plan_world_rt_cloud_shadow(g_world_rt_clouds,
                frame_graph_input.clouds, frame_constants.camera_history.visuals.clouds, body, g_history_epoch, flash,
                frame_graph_input.camera_history && !frame_graph_input.cloud_noise_pending);
            // When cloud settings jump (preset, cover, height, style, etc.),
            // drop one frame of quarter-res cloud view history so the new sky
            // appears cleanly without smearing the previous clouds.
            if (frame_graph_input.cloud_shadow_parts.reset_view
                && frame_constants.camera_history.visuals.quality[3] == 2
                && frame_resources.camera_history.mapped != nullptr) {
                const std::int32_t fresh_view = 1;
                std::memcpy(
                    static_cast<std::uint8_t*>(frame_resources.camera_history.mapped)
                        + offsetof(WorldRtCameraHistoryGpuData, visuals)
                        + offsetof(renderer::frame::WorldRtVisualsGpuData, quality)
                        + 3 * sizeof(std::int32_t),
                    &fresh_view,
                    sizeof(fresh_view));
            }
        }
        frame_graph_input.quad_blas_builds = &quad_builds;
        frame_graph_input.tlas_builds = &tlas_builds;
        g_world_rt_clouds.noise_recorded = !g_world_rt_clouds.noise_made;
        // The sky's tables, which the radiance cache's update and the trace
        // read.
        renderer::frame::record_world_rt_sky_tables(g_world_rt_sky_tables, cmd, frame_constants.camera_history.sky);
        // RTXPT's path tracer.
        renderer::device::begin_gpu_label(cmd, "Trace");
        g_rtxpt_record_micros = {};
        const renderer::frame::WorldRtFrameGraphRecordResult frame_graph_result = record_rtxpt_frame(cmd,
            frame_submit_slot_index, frame_resources, frame_tlas, sheets_tlas, section_table, frame_selection,
            frame_constants, frame_graph_input, wave_field, water_surface);
        renderer::device::end_gpu_label(cmd);
        trace_record_micros = elapsed_micros(graph_started);
        g_cpu_frames.trace.push_back(trace_record_micros);
        const auto rr_record_started = std::chrono::steady_clock::now();
        // Ray Reconstruction denoises the trace, the GLSL one or RTXPT's real
        // time, and upscales it to O on a frame whose resources were made for
        // it. When it records nothing usable, the frame shows the trace,
        // scaled to O (GOAL.md G4). Its stamps bracket nothing then.
        renderer::frame::write_frame_gpu_timestamp(
            g_frame_gpu_timestamps,
            cmd,
            frame_submit_slot_index,
            renderer::frame::FrameGpuTimestamp::ReconstructionBegin);
        renderer::device::begin_gpu_label(cmd, "Ray Reconstruction");
        const bool reconstructed = !reference && rtxpt_realtime()
            && frame_graph_result.trace_rays_called
            && frame_resources.rr_output.image != VK_NULL_HANDLE
            && record_ray_reconstruction(cmd, frame_resources, frame_constants, frame_temporal_state);
        renderer::device::end_gpu_label(cmd);
        renderer::frame::write_frame_gpu_timestamp(
            g_frame_gpu_timestamps,
            cmd,
            frame_submit_slot_index,
            renderer::frame::FrameGpuTimestamp::ReconstructionEnd);
        rr_record_micros = elapsed_micros(rr_record_started);
        const auto present_record_started = std::chrono::steady_clock::now();
        // Its halves take turns of a whole jitter cycle. Where its images
        // cannot be made the frame shows the trace.
        renderer::device::GpuRuntimeContext reference_runtime = gpu_runtime_context();
        const renderer::device::ImageResource* const reference_mean =
            reference && !g_rtxpt_trace && frame_graph_result.trace_rays_called
            ? renderer::frame::record_world_rt_reference(
                reference_runtime,
                g_world_rt_reference,
                frame_submit_slot_index,
                cmd,
                frame_resources.radiance,
                push.camera_origin,
                push.camera_forward,
                present_trace_jitter_phases(
                    VkExtent2D{frame_resources.radiance.width, frame_resources.radiance.height}))
            : nullptr;
        const bool reference_shown = reference_mean != nullptr;
        const renderer::device::ImageResource& shown = reference_shown
            ? *reference_mean
            : reconstructed ? frame_resources.rr_output : frame_resources.radiance;
        g_reference_frames.store(
            reference_shown ? g_world_rt_reference.pending.frames : 0u, std::memory_order_release);
        // The lightning, drawn on what the frame shows: Ray Reconstruction's
        // output, or its input where that did not run. The reference's mean
        // would gather it frame on frame, and shows none.
        if (!reference && rtxpt_realtime() && frame_graph_result.trace_rays_called) {
            draw_lightning(cmd, frame_submit_slot_index, frame_resources, frame_constants, shown, reconstructed);
        }
        // A trace whose overlay went to Ray Reconstruction, which then did
        // not run, is shown with the overlay laid over it.
        const bool overlaid = transparency_drawn && !reconstructed && !reference_shown;
        // The bench's burst: the luminance of what the frame shows, averaged
        // over the burst's frames; a new request starts a new mean.
        const bool burst = g_burst_requested.load(std::memory_order_acquire) && !reference_shown;
        renderer::frame::run_world_rt_burst(g_world_rt_reference, burst);
        if (burst) {
            (void)renderer::frame::record_world_rt_burst(reference_runtime, g_world_rt_reference,
                frame_submit_slot_index, cmd, shown, frame_resources.transparency, overlaid);
        }
        // A statistics request no submitted frame copied yet; a readback the
        // frame cannot record now (the last still copying, or no mean yet)
        // waits for a later frame.
        const std::uint64_t statistics_request =
            g_reference_statistics_request.load(std::memory_order_acquire);
        if (statistics_request != 0 && statistics_request != g_world_rt_reference.pending.readback_request) {
            (void)renderer::frame::record_world_rt_reference_readback(
                reference_runtime,
                g_world_rt_reference,
                cmd,
                statistics_request,
                g_frame_submit_context.next_frame_retire_signal_value + 1u,
                completed_frame_retire_timeline_value());
        }
        if (!g_world_rt_reference.retired.empty()) {
            renderer::frame::FrameRetireBatch batch{};
            batch.retire_signal_value = g_frame_submit_context.last_submitted_frame_retire_signal_value;
            batch.recycle_upload_buffers = false;
            batch.images = std::move(g_world_rt_reference.retired);
            g_world_rt_reference.retired.clear();
            g_frame_retire_thread.enqueue(std::move(batch));
        }
        // The present pass meters what the frame shows, resolves the exposure
        // and exposes it into the host ring. It binds its own pipelines,
        // descriptor set and push constants after NGX (dlss_rr.h).
        renderer::frame::WorldRtPresentPassInput present_input{};
        present_input.source = shown.image;
        present_input.source_view = shown.view;
        present_input.linear_depth = frame_resources.linear_depth.image;
        present_input.linear_depth_view = frame_resources.linear_depth.view;
        present_input.diffuse_albedo = frame_resources.diffuse_albedo.image;
        present_input.diffuse_albedo_view = frame_resources.diffuse_albedo.view;
        present_input.specular_albedo = frame_resources.specular_albedo.image;
        present_input.specular_albedo_view = frame_resources.specular_albedo.view;
        present_input.normal_roughness = frame_resources.normal_roughness.image;
        present_input.normal_roughness_view = frame_resources.normal_roughness.view;
        present_input.transparency = frame_resources.transparency.image;
        present_input.transparency_view = frame_resources.transparency.view;
        present_input.overlay = overlaid;
        present_input.source_extent = VkExtent2D{shown.width, shown.height};
        present_input.guide_extent =
            VkExtent2D{frame_resources.linear_depth.width, frame_resources.linear_depth.height};
        // RTXPT's real-time passes end on compute passes and on Ray
        // Reconstruction's transitions where it ran.
        present_input.source_stage = reconstructed || reference_shown
            ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            : rtxpt_realtime()
            ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            : VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
        present_input.target = target_image.image;
        present_input.target_view = target_image.view;
        present_input.target_extent = g_present_context.swapchain_extent;
        present_input.exposure = exposure_frame;
        // A held exposure adapts with time constants that outlast any run.
        // The radiance cache's colour debug views hold it: they are drawn at
        // the cache's pre-exposure, which follows the exposure, so metering
        // them would drive it without end (shaders/world_rt_integrator.glsl,
        // sharcDebugRadiance).
        renderer::frame::WorldRtExposureSettings exposure_settings = g_renderer_settings.exposure;
        // No eye adapts past what Minecraft shows of another dimension, or through blindness
        // and darkness: their light, sky and fog are on the scale where level-15 light shows
        // white (world_rt_sky.h), and the automatic exposure would raise them to a sunny
        // day's mid grey.
        if (const R2MinecraftFrameFacts* const facts = g_minecraft_frame_pose_facts.facts();
            facts != nullptr
            && ((facts->skybox != R2_MC_SKYBOX_OVERWORLD && facts->skybox != R2_MC_SKYBOX_UNKNOWN)
                || (facts->playerVisualEffectsMask
                       & (R2_MC_PLAYER_VISUAL_BLINDNESS | R2_MC_PLAYER_VISUAL_DARKNESS)) != 0)) {
            exposure_settings.min_ev100 = std::max(
                exposure_settings.min_ev100, renderer::frame::world_rt_level_15_white_ev100(exposure_settings));
        }
        const bool exposure_held = reference || g_exposure_hold_requested.load(std::memory_order_acquire);
        if (exposure_held) {
            exposure_settings.darken_seconds = 1.0e9f;
            exposure_settings.brighten_seconds = 1.0e9f;
        }
        present_input.exposure_settings = exposure_settings;
        present_input.white_balance = g_renderer_settings.white_balance_matrix;
        // DLSS Frame Generation (present/streamline.h): the ring image keeps
        // this frame's depth and motion and its camera, which the presenter
        // tags when Minecraft presents it. The converged references have
        // none.
        target_image.frame_generation_valid = false;
        const VkExtent2D render_extent{frame_resources.linear_depth.width, frame_resources.linear_depth.height};
        const bool frame_generation = !reference_shown && rtxpt_realtime()
            && (renderer::present::dxgi_frame_generation_wanted()
                || g_host_weather_wanted.load(std::memory_order_relaxed))
            && frame_resources.motion_vector.image != VK_NULL_HANDLE
            && ensure_frame_generation_images(target_image, render_extent);
        if (frame_generation) {
            present_input.motion_vector = frame_resources.motion_vector.image;
            present_input.motion_vector_view = frame_resources.motion_vector.view;
            present_input.frame_generation_depth = target_image.frame_generation_depth.image;
            present_input.frame_generation_depth_view = target_image.frame_generation_depth.view;
            present_input.frame_generation_motion = target_image.frame_generation_motion.image;
            present_input.frame_generation_motion_view = target_image.frame_generation_motion.view;
            present_input.near_plane = k_rr_near_plane_blocks;
        }
        // PsychoVisual's eye: the output settings' toggle and the selected
        // PsychoV's display, the camera's field of view and the eye's
        // settings; a held exposure holds the eye too.
        const renderer::present::OutputControls& output = g_present_context.composite_controls;
        const renderer::present::EyeDisplay eye_display = renderer::present::eye_display(output,
            renderer::present::composite_hdr(g_present_context), g_renderer_settings.eye.screen_white);
        present_input.eye.on = output.source[3] != 0.0f;
        present_input.eye.held = exposure_held;
        present_input.eye.seconds = eye_frame_seconds(std::chrono::steady_clock::now());
        present_input.eye.ring_to_display = eye_display.ring_to_display;
        present_input.eye.peak = eye_display.peak;
        present_input.eye.display_nits = eye_display.display_nits;
        present_input.eye.sdr_shaping = eye_display.sdr_shaping;
        present_input.eye.target_bt2020 = eye_display.target_bt2020;
        present_input.eye.anchor = eye_display.anchor;
        present_input.eye.logit_weight = eye_display.logit_weight;
        present_input.eye.exponent = eye_display.exponent;
        present_input.eye.compression = eye_display.compression;
        present_input.eye.fov_degrees = g_present_camera_fov_degrees;
        present_input.eye.settings = g_renderer_settings.eye;
        present_input.timestamps = &g_frame_gpu_timestamps;
        present_input.timestamp_slot = frame_submit_slot_index;
        renderer::device::GpuRuntimeContext present_runtime = gpu_runtime_context();
        const VkImageLayout target_layout = frame_graph_result.trace_rays_called
            ? renderer::frame::record_world_rt_present_pass(
                present_runtime,
                g_world_rt_present_pass,
                frame_submit_slot_index,
                cmd,
                present_input)
            : VK_IMAGE_LAYOUT_UNDEFINED;
        present_record_micros = elapsed_micros(present_record_started);
        if (target_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            // No graph was recorded; return the idle resources and let beginFrame
            // reset the command buffer and count the transient skip.
            renderer::frame::adopt_world_rt_frame_resources(frame_resource_lease);
            renderer::frame::release_adopted_world_rt_frame_resource_token(frame_resource_lease);
            return false;
        }
        frame_resources.storage_images_initialized = true;
        // RTXPT's sheets pass leaves the tiles' words describing the layer;
        // any other trace writes the layer past them.
        frame_resources.sheet_tiles_ready = rtxpt_realtime();
        target_image.current_layout = target_layout;
        if (frame_generation) {
            target_image.frame_generation_extent = render_extent;
            target_image.frame_generation_camera =
                frame_generation_camera(frame_constants, frame_temporal_state, render_extent);
            target_image.frame_generation_valid = true;
        }
        renderer::frame::end_world_rt_exposure(g_world_rt_exposure, frame_submit_slot_index, cmd);
        renderer::frame::end_frame_gpu_timestamps(
            g_frame_gpu_timestamps,
            cmd,
            frame_submit_slot_index,
            tlas_record.built);
        // Host composite: Minecraft draws hand and GUI over the world.
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer world host composite");
        command_buffer_open = false;
        note_stage_elapsed(
            graph_micros,
            unused_stage_max_micros,
            graph_started);

        const WorldRtFrameResourceToken adopted_frame_resource_token =
            renderer::frame::adopt_world_rt_frame_resources(frame_resource_lease);
        if (adopted_frame_resource_token.slot_index != frame_resource_token.slot_index
            || adopted_frame_resource_token.slot_generation
                != frame_resource_token.slot_generation
            || adopted_frame_resource_token.owner_identity
                != frame_resource_token.owner_identity) {
            throw std::runtime_error("world-rt-frame-resource-lease-adopt-mismatch");
        }
        g_pending_world_rt_temporal_frame_state = frame_temporal_state;
        g_pending_world_rt_temporal_frame_state_valid = true;
        g_recorded_present_camera = PresentCamera{
            g_present_camera_available,
            g_present_camera_frame_id,
            g_present_camera_x,
            g_present_camera_y,
            g_present_camera_z,
            g_present_camera_axes,
            g_present_camera_fov_degrees,
            g_present_camera_aspect_ratio};
        const renderer::frame::WorldRtPresentTraceResources* present_trace_resources =
            renderer::frame::adopted_world_rt_frame_resources(
                g_present_trace_resource_pool,
                frame_resource_token);
        if (present_trace_resources == nullptr) {
            throw std::runtime_error("world-rt-frame-resource-pool-has-no-adopted-slot");
        }

        g_last_error.clear();
        g_present_trace_last_error.clear();
        const std::uint64_t elapsed = elapsed_micros(frame_record_started);
        // The line is built only for a hitch: a frame under the threshold
        // formats nothing.
        if (elapsed >= k_world_rt_hitch_threshold_micros) log_world_rt_hitch(
            "world-rt-frame-record",
            elapsed,
            "frame=" + std::to_string(g_frame_index)
                + ":instances=" + std::to_string(frame_instance_count)
                + ":tlasBuilt=" + std::to_string(tlas_record.built ? 1 : 0)
                + ":slotsEvaluated=" + std::to_string(applied_scene_changes.slots_evaluated)
                + ":quads=" + std::to_string(frame_quad_count)
                + ":selUs=" + std::to_string(selection_micros)
                + ":quadsUs=" + std::to_string(quads_record_micros)
                + ":waterUs=" + std::to_string(water_record_micros)
                + ":reliefUs=" + std::to_string(relief_record_micros)
                + ":tableUs=" + std::to_string(table_record_micros)
                + ":sectionTableRows=" + std::to_string(section_table.rows_written)
                + ":lightUs=" + std::to_string(lighting_micros)
                + ":pipeUs=" + std::to_string(pipeline_micros)
                + ":resUs=" + std::to_string(resources_micros)
                + ":tlasUs=" + std::to_string(tlas_micros)
                + ":descUs=" + std::to_string(descriptors_micros)
                + ":constUs=" + std::to_string(constants_micros)
                + ":graphUs=" + std::to_string(graph_micros)
                + ":traceRecordUs=" + std::to_string(trace_record_micros)
                + ":rtxptUs=" + std::to_string(g_rtxpt_record_micros.record)
                + ":bakeUs=" + std::to_string(g_rtxpt_record_micros.bake)
                + ":bakeLightsUs=" + std::to_string(g_rtxpt_record_micros.bake_lights)
                + ":bakeSubmitUs=" + std::to_string(g_rtxpt_record_micros.bake_submit)
                + ":bakeStepsUs=" + [] {
                      // poll/open/prep/lights/environment/passes/close.
                      std::string steps;
                      for (const std::uint32_t micros : g_rtxpt_record_micros.bake_steps) {
                          steps += (steps.empty() ? "" : "/") + std::to_string(micros);
                      }
                      return steps;
                  }()
                + ":rrRecordUs=" + std::to_string(rr_record_micros)
                + ":rrCreated=" + std::to_string(renderer::ngx::rr_frame_facts().created ? 1 : 0)
                + ":rrReset=" + std::to_string(renderer::ngx::rr_frame_facts().reset ? 1 : 0)
                + ":presentRecordUs=" + std::to_string(present_record_micros));
        g_present_trace_prepared_resource_token =
            renderer::frame::release_adopted_world_rt_frame_resource_token(
                frame_resource_lease);
        return true;
    } catch (const renderer::device::VulkanDeviceLostError&) {
        if (frame_resource_lease.valid()) {
            if (frame_resource_lease.checked_out()) {
                renderer::frame::adopt_world_rt_frame_resources(frame_resource_lease);
            }
            renderer::frame::release_adopted_world_rt_frame_resource_token(
                frame_resource_lease);
        }
        throw;
    } catch (const std::exception& e) {
        const std::uint64_t elapsed = elapsed_micros(frame_record_started);
        log_world_rt_hitch(
            "world-rt-frame-record",
            elapsed,
            "frame=" + std::to_string(g_frame_index)
                + ":exception=" + std::string(e.what()));
        if (frame_descriptor_cache != nullptr) {
            renderer::frame::clear_world_rt_descriptor_cache_key(
                *frame_descriptor_cache);
        }
        if (!g_native_device_blocked) {
            if (command_buffer_open) {
                const VkResult reset = vkResetCommandBuffer(cmd, 0);
                check(reset, "vkResetCommandBuffer WORLD record failure");
                command_buffer_open = false;
            }
            renderer::device::GpuRuntimeContext context = gpu_runtime_context();
            renderer::frame::release_and_destroy_world_rt_frame_resources_after_record_failure(
                context,
                frame_resource_lease);
        } else if (frame_resource_lease.valid()) {
            if (frame_resource_lease.checked_out()) {
                renderer::frame::adopt_world_rt_frame_resources(frame_resource_lease);
            }
            renderer::frame::release_adopted_world_rt_frame_resource_token(
                frame_resource_lease);
        }
        g_present_trace_prepared_resource_token = {};
        renderer::frame::reset_world_rt_temporal_frame_state(g_pending_world_rt_temporal_frame_state);
        g_pending_world_rt_temporal_frame_state_valid = false;
        g_present_trace_last_error = e.what();
        set_world_rt_failure(failure_stage, e.what());
        throw;
    }
}

void reset_minecraft_frame_facts(std::string_view reason) {
    g_minecraft_frame_pose_facts.clear();
    g_frame_content_mode_code = R2_MC_CONTENT_DIAGNOSTIC;
    g_frame_content_mode = "DIAGNOSTIC";
    g_frame_content_reason = std::string(reason);
    g_frame_content_reason_hash = std::numeric_limits<std::uint64_t>::max();
}

void invalidate_render_frame_submission(std::string_view reason) {
    const std::string effective_reason = reason.empty()
        ? "render-frame-export-unavailable"
        : std::string(reason);
    g_previous_present_camera = {};
    g_present_camera_available = false;
    g_present_camera_frame_id = 0;
    g_render_frame_camera_available = false;
    g_render_frame_camera_frame_id = 0;
    g_present_camera_source = "none";
    reset_temporal_frame_history();
    reset_minecraft_frame_facts(effective_reason);
    g_present_trace_last_error = effective_reason;
}

// Each owner is sampled once. JSON formatting happens after releasing these locks.
renderer::diag::CountersSnapshot renderer_counters_snapshot() {
    const std::scoped_lock lock(g_mutex);
    renderer::diag::CountersSnapshot counters{};
    const auto palette = g_section_palette_admission_lane.pipeline_counts();
    const auto residency = g_scene_residency_lane.counts();
    const auto committed = g_committed_scene_generation_owner.acquire();
    const auto& budget = g_device_context.memory_budget;
    counters.initialized = g_initialized;
    counters.present_available = g_present_available;
    counters.world_in_game = g_world_in_game;
    counters.frame_index = g_frame_index;
    counters.world_generation = g_world_session_generation.load(std::memory_order_relaxed);
    counters.resource_generation = g_active_resource_generation.load(std::memory_order_relaxed);
    counters.frames_begun = g_world_frames.begun.load(std::memory_order_relaxed);
    counters.frames_submitted = g_world_frames.submitted.load(std::memory_order_relaxed);
    counters.frames_skipped = g_world_frames.skipped.load(std::memory_order_relaxed);
    counters.host_composite_failures = g_host_composite_failed_count.load(std::memory_order_relaxed);
    counters.sections_received = g_sections_received.load(std::memory_order_relaxed);
    counters.sections_meshed = palette.meshed_total_count;
    counters.meshing_failures = palette.failed_total_count;
    counters.mesh_queued = palette.queued_count;
    counters.mesh_in_flight = palette.worker_count;
    counters.mesh_ready = palette.ready_surface_count;
    counters.residency_pending = residency.pending_count;
    counters.residency_in_flight = residency.in_flight_count;
    counters.residency_ready = residency.ready_count;
    counters.residency_dropped = residency.dropped_count;
    counters.residency_completed = residency.completed_count;
    counters.residency_budget_rejections = residency.budget_rejected_count;
    counters.residency_stale_discards = residency.stale_discard_count;
    counters.opacity_micromap_fallbacks = renderer::scene::section_opacity_micromap_fallbacks();
    counters.resident_sections = committed != nullptr ? committed->ready_slot_count : 0;
    counters.no_surface_sections = palette.no_surface_count;
    counters.publication_failures = g_chunk_publication_worker.counts().failure_count;
    counters.memory_budget_valid = budget.valid;
    counters.device_local_budget_bytes = budget.valid ? budget.device_local_budget_bytes : 0;
    counters.device_local_usage_bytes = budget.valid ? budget.device_local_usage_bytes : 0;
    if (g_gpu_allocator != nullptr) {
        counters.section_budget_bytes = g_gpu_allocator->pool_byte_limit(renderer::device::GpuMemoryPool::section);
        counters.section_allocated_bytes = g_gpu_allocator->pool_bytes(renderer::device::GpuMemoryPool::section);
    }
    if (const std::shared_ptr<renderer::texture::TextureStore> textures =
            g_section_palette_admission_lane.textures()) {
        const renderer::texture::TextureStoreCounters store = textures->counters();
        counters.textures = {store.textures, store.missing, store.over_capacity, store.unreadable_images,
            store.rejected_maps, store.pages, store.page_bytes, store.uploads, store.upload_bytes,
            store.animations_omitted, store.images_omitted, store.failed_uploads, store.without_records};
        counters.textures.ctm_unavailable = textures->ctm_rules_failed();
        counters.textures.material_features = g_world_rt_pipeline_cache.material_features;
        counters.textures.material_features_wanted = g_material_features.load(std::memory_order_relaxed);
        if (const std::shared_ptr<const renderer::asset::CtmRules> ctm = textures->ctm_rules_if_read()) {
            const renderer::asset::CtmCounters c = ctm->counters();
            counters.textures.ctm_files = c.files;
            counters.textures.ctm_rules = c.rules;
            counters.textures.ctm_unsupported_rules = c.unsupported_rules;
            counters.textures.ctm_ignored_files = c.ignored_files;
            counters.textures.ctm_unreadable_files = c.unreadable_files;
            counters.textures.ctm_missing_tiles = c.missing_tiles;
            counters.textures.ctm_failed_states = c.failed_states;
            counters.textures.ctm_tiled_quads = c.tiled_quads;
            counters.textures.ctm_unsupported_quads = c.unsupported_quads;
            counters.textures.ctm_linked_cut_quads = c.linked_cut_quads;
        }
    }
    counters.camera_frame_id = g_render_frame_camera_available ? g_render_frame_camera_frame_id : 0;
    if (const auto* facts = g_minecraft_frame_pose_facts.facts()) {
        counters.frame_facts_available = true;
        counters.minecraft_frame_id = facts->frameId;
        counters.dimension_hash = facts->dimensionIdHash;
        counters.provided_facts_mask = facts->providedFactsMask;
        counters.missing_required_facts_mask = facts->missingRequiredFactsMask;
        counters.content_mode = facts->contentMode;
        counters.weather_mode = facts->weatherMode;
        counters.skybox = facts->skybox;
        counters.fog_type = facts->fogType;
    }
    counters.dlss_rr = renderer::ngx::rr_counters();
    counters.entities = renderer::frame::world_rt_entity_counters();
    counters.particles = renderer::frame::world_rt_particle_counters();
    counters.weather = renderer::frame::world_rt_weather_counters();
    counters.sky.dataset = renderer::sky::prague_sky_state_name(g_prague_sky_loader.state());
    if (g_prague_sky != nullptr) {
        counters.sky.dataset_in_system_memory = g_prague_sky->system_memory;
        counters.sky.dataset_bytes = g_prague_sky->buffer.size;
        counters.sky.bright_stars = g_prague_sky->star_count;
    }
    counters.sky.frames_without_dataset = g_sky_omission_counts.without_dataset;
    counters.sky.frames_without_day_time = g_sky_omission_counts.without_day_time;
    counters.rtxpt = g_rtxpt_frame.counts();
    counters.rtxpt.tracing = g_rtxpt_trace;
    return counters;
}

void throw_java(JNIEnv* env, const std::string& message) {
    jclass exception_class = env->FindClass("java/lang/RuntimeException");
    if (exception_class != nullptr) {
        env->ThrowNew(exception_class, message.c_str());
    }
}

int size_to_int(size_t size) {
    return size > static_cast<size_t>(std::numeric_limits<int>::max())
        ? std::numeric_limits<int>::max()
        : static_cast<int>(size);
}

// Render thread: republishes the camera when its section, the dimension or
// its availability changes. Only atomic stores; the position is the one at
// the section crossing.
bool g_priority_camera_published = false;
bool g_priority_camera_published_available = false;
std::uint64_t g_priority_camera_published_dimension_hash = 0;
int g_priority_camera_published_section_x = 0;
int g_priority_camera_published_section_y = 0;
int g_priority_camera_published_section_z = 0;

void publish_priority_camera() {
    const bool available = g_present_camera_available;
    const std::uint64_t dimension_hash = g_minecraft_frame_pose_facts.dimension_hash();
    const int section_x = camera_section_coordinate(g_present_camera_x);
    const int section_y = camera_section_coordinate(g_present_camera_y);
    const int section_z = camera_section_coordinate(g_present_camera_z);
    if (g_priority_camera_published
        && g_priority_camera_published_available == available
        && g_priority_camera_published_dimension_hash == dimension_hash
        && g_priority_camera_published_section_x == section_x
        && g_priority_camera_published_section_y == section_y
        && g_priority_camera_published_section_z == section_z) {
        return;
    }
    // Seqlock writer: an odd sequence marks the fields as being written.
    const std::uint64_t sequence =
        g_priority_camera.sequence.load(std::memory_order_relaxed);
    g_priority_camera.sequence.store(sequence + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    g_priority_camera.available.store(available, std::memory_order_relaxed);
    g_priority_camera.dimension_hash.store(dimension_hash, std::memory_order_relaxed);
    g_priority_camera.x.store(g_present_camera_x, std::memory_order_relaxed);
    g_priority_camera.y.store(g_present_camera_y, std::memory_order_relaxed);
    g_priority_camera.z.store(g_present_camera_z, std::memory_order_relaxed);
    g_priority_camera.sequence.store(sequence + 2, std::memory_order_release);
    g_priority_camera_published = true;
    g_priority_camera_published_available = available;
    g_priority_camera_published_dimension_hash = dimension_hash;
    g_priority_camera_published_section_x = section_x;
    g_priority_camera_published_section_y = section_y;
    g_priority_camera_published_section_z = section_z;
}

// Publication worker only: what it last applied.
std::uint64_t g_priority_camera_applied_sequence = 0;
std::uint64_t g_priority_camera_applied_world_generation = 0;
std::uint64_t g_priority_camera_applied_dimension = 0;
std::uint64_t g_priority_camera_applied_resource_generation = 0;

bool priority_camera_pending() {
    return g_priority_camera.sequence.load(std::memory_order_acquire)
            != g_priority_camera_applied_sequence
        || g_world_session_generation.load(std::memory_order_acquire)
            != g_priority_camera_applied_world_generation
        || g_active_resource_generation.load(std::memory_order_acquire)
            != g_priority_camera_applied_resource_generation;
}

struct PriorityCamera {
    std::uint64_t sequence = 0;
    bool available = false;
    std::uint64_t dimension_hash = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

// Seqlock reader of the published camera; any thread.
PriorityCamera read_priority_camera() {
    PriorityCamera camera{};
    for (;;) {
        camera.sequence = g_priority_camera.sequence.load(std::memory_order_acquire);
        if ((camera.sequence & 1u) != 0) {
            std::this_thread::yield();
            continue;
        }
        camera.available = g_priority_camera.available.load(std::memory_order_relaxed);
        camera.dimension_hash = g_priority_camera.dimension_hash.load(std::memory_order_relaxed);
        camera.x = g_priority_camera.x.load(std::memory_order_relaxed);
        camera.y = g_priority_camera.y.load(std::memory_order_relaxed);
        camera.z = g_priority_camera.z.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (g_priority_camera.sequence.load(std::memory_order_relaxed) == camera.sequence) {
            return camera;
        }
    }
}

// Section admission lane workers: the camera meshing works outward from.
std::optional<renderer::scene_async::SectionCompileCamera> section_palette_camera(void*) {
    const PriorityCamera camera = read_priority_camera();
    if (!camera.available || camera.dimension_hash == 0) {
        return std::nullopt;
    }
    return renderer::scene_async::SectionCompileCamera{
        camera.sequence,
        camera.dimension_hash,
        camera_section_coordinate(camera.x),
        camera_section_coordinate(camera.y),
        camera_section_coordinate(camera.z),
        k_required_local_ring_radius_chunks,
        g_native_section_proxy_store.residency_horizon_ring()};
}

// Publication worker, scene mutex held: the residency lane and the proxy
// store prioritise around the published camera.
void apply_priority_camera_locked() {
    if (!priority_camera_pending()) {
        return;
    }
    const PriorityCamera camera = read_priority_camera();
    const std::uint64_t world_generation =
        g_world_session_generation.load(std::memory_order_acquire);
    const std::uint64_t resource_generation =
        g_active_resource_generation.load(std::memory_order_acquire);
    g_scene_residency_lane.update_camera(
        renderer::scene_async::SceneResidencyCamera{camera.available, camera.x, camera.y, camera.z});
    const bool required_region_available = camera.available && camera.dimension_hash != 0;
    std::string dimension;
    if (required_region_available) {
        dimension = renderer::seam::packet_dimension_hash_text(camera.dimension_hash);
    }
    g_native_section_proxy_store.configure_required_local_region(
        required_region_available,
        dimension,
        camera_section_coordinate(camera.x),
        camera_section_coordinate(camera.y),
        camera_section_coordinate(camera.z),
        k_required_local_ring_radius_chunks);
    if (g_native_section_proxy_store.residency_horizon_ring()
            != renderer::scene::kSectionResidencyUnlimitedHorizon
        || camera.dimension_hash != g_priority_camera_applied_dimension) {
        // The horizon moved with the camera over debt it held back, or the camera came
        // to a dimension with debt of its own from an earlier visit.
        g_section_palette_admission_lane.notify_work();
    }
    g_priority_camera_applied_dimension = camera.dimension_hash;
    g_priority_camera_applied_sequence = camera.sequence;
    g_priority_camera_applied_world_generation = world_generation;
    g_priority_camera_applied_resource_generation = resource_generation;
}

renderer::frame::ChunkReadyPublishBudgets chunk_publication_budgets(void*) {
    return current_chunk_ready_publish_budgets();
}

void chunk_publication_mark_device_blocked(void*, const std::string& reason) {
    throw std::runtime_error(reason.empty() ? "chunk-publication-device-blocked" : reason);
}

void chunk_publication_require_device_ready(void*, const char* where) {
    if (!g_native_device_blocked_for_workers.load(std::memory_order_acquire)) {
        return;
    }
    std::ostringstream out;
    out << (where == nullptr ? "chunk publication" : where)
        << " blocked because native device is terminal";
    throw renderer::device::VulkanDeviceLostError(out.str());
}

void chunk_publication_log_line(void*, const std::string& text) {
    log_line(text);
}

void chunk_publication_log_hitch(
    void*,
    const std::string_view stage,
    const std::uint64_t elapsed_micros,
    const std::string_view detail) {
    log_world_rt_hitch(stage, elapsed_micros, detail);
}

renderer::scene::SectionAuthorityDecision chunk_publication_section_authority(
    void*,
    const std::string_view section_key,
    const renderer::scene::SectionSourcePath source_path) {
    return section_authority_decision(section_key, source_path);
}

renderer::scene_async::ChunkPublicationPump chunk_publication_pump() {
    renderer::scene_async::ChunkPublicationPump pump{};
    pump.palette_lane = &g_section_palette_admission_lane;
    pump.residency_lane = &g_scene_residency_lane;
    pump.proxy_store = &g_native_section_proxy_store;
    pump.section_capacity = k_section_resident_slot_capacity;
    pump.palette_stage_batch_size = k_section_palette_publication_stage_batch_size;
    pump.budgets = chunk_publication_budgets;
    pump.mark_device_blocked = chunk_publication_mark_device_blocked;
    pump.require_device_ready = chunk_publication_require_device_ready;
    pump.log_line = chunk_publication_log_line;
    pump.log_hitch = chunk_publication_log_hitch;
    pump.section_authority = chunk_publication_section_authority;
    pump.destroy_proxy_slot = destroy_native_section_proxy_slot;
    return pump;
}

void publish_ready_native_section_proxy_resources() {
    renderer::scene_async::ChunkPublicationPump pump = chunk_publication_pump();
    renderer::scene_async::publish_ready_native_section_proxy_resources(pump);
}

void relieve_native_section_proxy_residency_pressure() {
    renderer::scene_async::ChunkPublicationPump pump = chunk_publication_pump();
    renderer::scene_async::relieve_native_section_proxy_residency_pressure(pump);
}

struct FrameSnapshotDispatchResult {
    bool admitted = false;
    std::string action = "validated";
    std::string detail;
    uint64_t frame_id = 0;
    int viewport_width = 0;
    int viewport_height = 0;
};

struct MinecraftFrameFactsDispatchResult {
    bool admitted = false;
    std::string action = "validated";
    std::string detail;
    uint64_t frame_id = 0;
    uint32_t missing_required_facts_mask = 0;
};

renderer::scene::SectionAuthority presenting_section_authority_for(std::string_view section_key) {
    (void)section_key;
    return renderer::scene::product_section_authority();
}

renderer::scene::SectionAuthorityDecision section_authority_decision(
    std::string_view section_key,
    renderer::scene::SectionSourcePath source) {
    return renderer::scene::decide_section_authority(
        section_key,
        source,
        presenting_section_authority_for(section_key));
}

renderer::asset::ResourceSourceKind asset_source_kind(std::uint32_t kind) {
    switch (kind) {
        case R2_SOURCE_KIND_DIRECTORY:
            return renderer::asset::ResourceSourceKind::Directory;
        case R2_SOURCE_KIND_ZIP:
            return renderer::asset::ResourceSourceKind::Zip;
        default:
            return renderer::asset::ResourceSourceKind::Forwarded;
    }
}

renderer::asset::ResourcePackStack resource_pack_stack_from_manifest(
    const renderer::seam::DecodedSourceManifest& manifest) {

    std::vector<renderer::asset::ResourcePackSource> sources;
    sources.reserve(manifest.sources.size());
    for (const renderer::seam::DecodedSourceManifestSource& decoded_source : manifest.sources) {
        renderer::asset::ResourcePackSource source;
        source.pack_id = decoded_source.pack_id;
        source.kind = asset_source_kind(decoded_source.kind);
        source.priority_index = decoded_source.priority_index;
        source.flags = decoded_source.flags;
        source.layers.reserve(decoded_source.layers.size());
        for (const renderer::seam::DecodedSourceManifestLayer& decoded_layer : decoded_source.layers) {
            source.layers.push_back(renderer::asset::ResourcePackLayer{
                asset_source_kind(decoded_layer.kind),
                decoded_layer.root_path,
                decoded_layer.prefix,
                decoded_layer.flags,
            });
        }
        source.filters.reserve(decoded_source.filters.size());
        for (const renderer::seam::DecodedSourceManifestFilter& decoded_filter : decoded_source.filters) {
            source.filters.push_back(renderer::asset::ResourcePackFilter{
                decoded_filter.namespace_pattern,
                decoded_filter.path_pattern,
                decoded_filter.flags,
            });
        }
        sources.push_back(std::move(source));
    }

    renderer::asset::ResourcePackStack stack;
    stack.set_sources(std::move(sources));
    return stack;
}

// Cold path, on a section admission lane worker: native's block-state id
// space for a resource generation. Stored sections re-mesh by themselves.
void apply_block_state_registry_packet(
    const R2PacketHeader& header,
    const std::span<const std::uint8_t> payload) {
    renderer::seam::BlockStateRegistryDecodeResult decoded =
        renderer::seam::decode_block_state_registry(payload.data(), payload.size());
    if (!decoded.ok) {
        g_section_palette_admission_lane.note_failed_sections(1);
        log_line("NATIVE_RENDERER_BLOCK_STATE_REGISTRY_REJECTED error=" + decoded.error);
        return;
    }
    const auto registry_snapshot =
        std::make_shared<renderer::seam::DecodedBlockStateRegistry>(std::move(decoded.registry));
    g_section_palette_admission_lane.set_block_state_registry(
        registry_snapshot,
        header.resourceGeneration);
    log_line("NATIVE_RENDERER_BLOCK_STATE_REGISTRY states="
        + std::to_string(registry_snapshot->entries.size())
        + " generation=" + std::to_string(registry_snapshot->registry_generation));
}

// A decoded SOURCE_MANIFEST waits here for the client thread: its resource
// generation switch changes frame state, so beginFrame applies it.
struct PendingSourceManifest {
    std::shared_ptr<const renderer::asset::ResourcePackStack> stack;
    std::uint64_t resource_generation = 0;
    // The LabPBR maps its packs carry (frame/world_rt_pipeline_cache.h).
    std::uint32_t material_features = renderer::frame::kWorldRtMaterialAll;
    std::string summary;
};

// The LabPBR maps the packs carry, by their files: a normal map (_n) under
// any namespace's textures/ or optifine/ (connected-texture tiles), and a
// specular map (_s) from a pack other than RADSER2's own material maps.
// Files under textures/particle/, textures/gui/ and textures/font/ do not
// count: the tracer shades none of them as a surface, and vanilla's
// particle/sga_n.png is the glyph "n". A map is not matched to its texture
// by name (older packs pair them under names the loader maps), so a stray
// _n.png can only turn a feature on, never off. A pack that cannot be
// listed counts as carrying both.
std::uint32_t pack_material_features(const renderer::asset::ResourcePackStack& packs) {
    std::uint32_t features = 0;
    for (std::uint32_t pack = 0; pack < packs.pack_count(); ++pack) {
        const bool own_maps = packs.pack_is_radser2_materials(pack);
        for (const std::string_view directory : {std::string_view("textures/"), std::string_view("optifine/")}) {
            std::uint64_t failures = 0;
            std::vector<std::string> files;
            try {
                files = packs.list_pack_files(pack, directory, &failures);
            } catch (...) {
                failures = 1;
            }
            if (failures != 0) {
                return renderer::frame::kWorldRtMaterialAll;
            }
            for (const std::string& file : files) {
                const std::size_t slash = file.find('/', 7);
                const std::string_view relative = std::string_view(file).substr(slash + 1);
                if (relative.starts_with("textures/particle/") || relative.starts_with("textures/gui/")
                    || relative.starts_with("textures/font/")) {
                    continue;
                }
                if (file.ends_with("_n.png")) {
                    features |= renderer::frame::kWorldRtMaterialNormalMaps;
                } else if (file.ends_with("_s.png") && !own_maps) {
                    features |= renderer::frame::kWorldRtMaterialSpecularMaps;
                }
            }
        }
    }
    return features;
}

std::mutex g_pending_source_manifest_mutex;
std::optional<PendingSourceManifest> g_pending_source_manifest;
std::atomic_bool g_pending_source_manifest_ready{false};

#include "scene/resource_generation_transition.inl"

// Cold path, on a section admission lane worker: decode the manifest and
// open its packs, then hand it to the client thread.
void prepare_source_manifest_packet(const std::span<const std::uint8_t> payload) {
    const renderer::seam::SourceManifestDecodeResult decoded =
        renderer::seam::decode_source_manifest(payload.data(), payload.size());
    if (!decoded.ok) {
        g_section_palette_admission_lane.note_failed_sections(1);
        log_line("NATIVE_RENDERER_SOURCE_MANIFEST_REJECTED error=" + decoded.error);
        return;
    }
    const std::size_t source_count = decoded.manifest.sources.size();
    const std::size_t layer_count = decoded.manifest.layer_count();
    const std::size_t filter_count = decoded.manifest.filter_count();
    std::size_t directory_layers = 0;
    std::size_t zip_layers = 0;
    std::size_t forwarded_layers = 0;
    std::string first_layer;
    std::string first_file_layer;
    for (const renderer::seam::DecodedSourceManifestSource& source : decoded.manifest.sources) {
        for (const renderer::seam::DecodedSourceManifestLayer& layer : source.layers) {
            if (first_layer.empty()) {
                first_layer = source.pack_id + ":" + layer.root_path + ":" + layer.prefix;
            }
            const renderer::asset::ResourceSourceKind kind = asset_source_kind(layer.kind);
            if (kind == renderer::asset::ResourceSourceKind::Directory) {
                ++directory_layers;
            } else if (kind == renderer::asset::ResourceSourceKind::Zip) {
                ++zip_layers;
            } else {
                ++forwarded_layers;
            }
            if (first_file_layer.empty()) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(std::filesystem::path(layer.root_path), ec)) {
                    first_file_layer = source.pack_id + ":" + layer.root_path + ":" + layer.prefix;
                }
            }
        }
    }
    // Building the stack maps and indexes every zip layer.
    const auto open_started = std::chrono::steady_clock::now();
    const auto resource_stack_snapshot =
        std::make_shared<renderer::asset::ResourcePackStack>(
            resource_pack_stack_from_manifest(decoded.manifest));
    const std::uint64_t open_micros = elapsed_micros(open_started);
    const std::size_t unreadable_layers = resource_stack_snapshot->unreadable_layer_count();
    PendingSourceManifest pending{};
    pending.stack = resource_stack_snapshot;
    pending.resource_generation = decoded.manifest.resource_generation;
    pending.material_features = pack_material_features(*resource_stack_snapshot);
    pending.summary = "NATIVE_RENDERER_SOURCE_MANIFEST sources="
        + std::to_string(source_count)
        + " layers=" + std::to_string(layer_count)
        + " directoryLayers=" + std::to_string(directory_layers)
        + " zipLayers=" + std::to_string(zip_layers)
        + " forwardedLayers=" + std::to_string(forwarded_layers)
        + " filters=" + std::to_string(filter_count)
        + " generation=" + std::to_string(decoded.manifest.resource_generation)
        + " firstLayer=" + first_layer
        + " firstFileLayer=" + first_file_layer
        + " unreadableLayers=" + std::to_string(unreadable_layers)
        + " openMicros=" + std::to_string(open_micros);
    {
        const std::scoped_lock lock(g_pending_source_manifest_mutex);
        g_pending_source_manifest = std::move(pending);
    }
    g_pending_source_manifest_ready.store(true, std::memory_order_release);
}

// Client thread, at beginFrame (g_mutex held): switch to a prepared manifest.
void apply_pending_source_manifest() {
    if (!g_pending_source_manifest_ready.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    std::optional<PendingSourceManifest> pending;
    {
        const std::scoped_lock lock(g_pending_source_manifest_mutex);
        pending = std::move(g_pending_source_manifest);
        g_pending_source_manifest.reset();
    }
    if (!pending.has_value()) {
        return;
    }
    const std::uint64_t previous_resource_generation =
        g_active_resource_generation.load(std::memory_order_relaxed);
    const bool resource_generation_changed = previous_resource_generation != 0
        && previous_resource_generation != pending->resource_generation;
    g_active_resource_generation.store(
        pending->resource_generation,
        std::memory_order_release);
    if (resource_generation_changed) {
        invalidate_resource_generation_scene(pending->resource_generation);
    }
    // The generation's textures, each loaded when a section or block entity
    // first draws it. A store that cannot be made leaves the lane without
    // assets, so nothing new compiles (logged).
    std::shared_ptr<renderer::texture::TextureStore> textures;
    try {
        textures = std::make_shared<renderer::texture::TextureStore>(pending->stack, g_texture_uploads.get());
    } catch (const std::exception& error) {
        log_line(std::string("TEXTURE_STORE_UNAVAILABLE reason=") + error.what());
    }
    g_section_palette_admission_lane.set_resource_stack(
        pending->stack,
        std::move(textures),
        pending->resource_generation);
    renderer::frame::set_world_rt_entity_resources(pending->stack, pending->resource_generation);
    g_end_sky_stack = pending->stack;
    g_end_sky_stack_generation = pending->resource_generation;
    g_material_features.store(pending->material_features, std::memory_order_relaxed);
    remember_material_features(pending->material_features);
    renderer::frame::set_world_rt_particle_resources(pending->stack, pending->resource_generation);
    log_line(pending->summary);
}

void section_palette_lane_log_line(void*, const std::string& line) {
    log_line(line);
}

// Sections that left the terrain store: withdraw their pending builds,
// retire their proxies under one scene lock and publish once.
void retire_terrain_sections(
    void*,
    const std::vector<renderer::scene_async::TerrainSectionIdentity>& sections) {
    try {
        for (const renderer::scene_async::TerrainSectionIdentity& section : sections) {
            g_scene_residency_lane.remove_identity(section.identity_key);
        }
        const std::scoped_lock scene_lock(g_scene_commit_mutex);
        for (const renderer::scene_async::TerrainSectionIdentity& section : sections) {
            (void)retire_native_section_proxy_by_identity_locked(
                section.dimension,
                section.section_key);
        }
        publish_committed_native_section_proxy_scene_locked();
    } catch (const std::exception& error) {
        log_line(std::string("NATIVE_RENDERER_TERRAIN_RETIRE_FAILED error=") + error.what());
    }
}

// BLOCK_STATE_REGISTRY and SOURCE_MANIFEST, in packet order with the
// terrain they precede.
void handle_terrain_cold_packet(
    void*,
    const R2PacketHeader& header,
    const std::span<const std::uint8_t> payload) {
    try {
        if (header.packetType == R2_PKT_BLOCK_STATE_REGISTRY) {
            apply_block_state_registry_packet(header, payload);
        } else if (header.packetType == R2_PKT_SOURCE_MANIFEST) {
            prepare_source_manifest_packet(payload);
        }
    } catch (const std::exception& error) {
        g_section_palette_admission_lane.note_failed_sections(1);
        log_line(std::string("NATIVE_RENDERER_TERRAIN_COLD_PACKET_FAILED type=")
            + std::to_string(header.packetType) + " error=" + error.what());
    }
}

// The terrain's precipitation tiles, for the weather's map, and its failures
// that may have kept some back.
void submit_terrain_precipitation(
    void*,
    const std::vector<renderer::scene::TerrainPrecipitationTile>& tiles,
    const std::uint32_t epoch) {
    renderer::frame::submit_world_rt_precipitation(tiles, epoch);
}

void note_terrain_precipitation_lost(void*) {
    renderer::frame::note_world_rt_precipitation_lost();
}

void configure_section_palette_admission_lane() {
    g_section_palette_admission_lane.configure_terrain_store(&g_terrain_store);
    g_section_palette_admission_lane.configure(
        renderer::scene_async::SectionPaletteAdmissionLaneConfig{
            section_palette_lane_log_line,
            nullptr,
            section_palette_camera,
            retire_terrain_sections,
            handle_terrain_cold_packet,
            &g_section_visible_latency,
            submit_terrain_precipitation,
            note_terrain_precipitation_lost});
}

void start_section_palette_admission_worker() {
    configure_section_palette_admission_lane();
    g_section_palette_admission_lane.start();
}

void stop_section_palette_admission_worker() {
    g_region_column_reader.stop();
    g_section_palette_admission_lane.stop();
}

void clear_section_palette_transient_work() {
    g_section_palette_admission_lane.clear_transient_work();
}

void publish_ready_section_palette_admissions() {
    renderer::scene_async::ChunkPublicationPump pump = chunk_publication_pump();
    renderer::scene_async::publish_ready_section_palette_admissions(pump);
}

bool section_residency_horizon_review_due() {
    return g_native_section_proxy_store.residency_horizon_ring()
            != renderer::scene::kSectionResidencyUnlimitedHorizon
        && std::chrono::steady_clock::now() >= g_section_residency_horizon_next_review;
}

// Publication worker, scene mutex held: at most once a second, a limited
// horizon widens by a ring while the budget has room for it.
void review_section_residency_horizon_locked() {
    if (!section_residency_horizon_review_due()) {
        return;
    }
    g_section_residency_horizon_next_review =
        std::chrono::steady_clock::now() + k_section_residency_horizon_review_interval;
    if (g_native_section_proxy_store.grow_residency_horizon()) {
        log_line("NATIVE_RENDERER_SECTION_RESIDENCY_HORIZON ring="
            + std::to_string(g_native_section_proxy_store.residency_horizon_ring()));
    }
}

bool chunk_publication_worker_has_work() {
    if (priority_camera_pending()
        || section_residency_horizon_review_due()
        || g_section_residency_pressure_due.load(std::memory_order_acquire)) {
        return true;
    }
    const renderer::scene_async::SectionPaletteReadyQueueSnapshot palette =
        g_section_palette_admission_lane.ready_snapshot();
    if (palette.ready_count > 0) {
        return true;
    }
    const renderer::scene_async::SceneResidencyCounts residency =
        g_scene_residency_lane.counts();
    return residency.ready_count > 0
        || residency.dropped_count > 0
        || residency.has_error;
}

// Publication follows the work it has, never the frame time: each pass
// publishes up to its fixed item and wall budgets.
bool chunk_publication_worker_can_publish() {
    return g_chunk_publication_worker_gate.enabled()
        && !g_native_device_blocked_for_workers.load(std::memory_order_acquire);
}

void chunk_publication_worker_publish_once() {
    apply_priority_camera_locked();
    review_section_residency_horizon_locked();
    try {
        publish_ready_section_palette_admissions();
        publish_ready_native_section_proxy_resources();
        if (g_section_residency_pressure_due.exchange(false, std::memory_order_acq_rel)) {
            relieve_native_section_proxy_residency_pressure();
        }
    } catch (...) {
        // A bounded pump may have committed an earlier batch before a later
        // batch fails. Publish that coherent prefix before failing the worker.
        publish_committed_native_section_proxy_scene_locked();
        throw;
    }
    publish_committed_native_section_proxy_scene_locked();
}

void chunk_publication_worker_report_error(const std::string& error) {
    const std::scoped_lock terminal_lock(g_device_terminal_mutex);
    g_chunk_publication_worker_gate.report_failure(error);
    g_native_device_blocked_for_workers.store(true, std::memory_order_release);
}

void consume_chunk_publication_worker_failure() {
    const std::string error =
        g_chunk_publication_worker_gate.take_failure();
    if (!error.empty()) {
        mark_native_device_blocked("chunk-publication-worker:" + error);
    } else if (g_native_device_blocked_for_workers.load(std::memory_order_acquire)
        && !g_native_device_blocked) {
        mark_native_device_blocked("background-gpu-worker-reported-terminal-device-loss");
    }
}

void start_chunk_publication_worker() {
    // The new worker applies the current camera on its first pass.
    g_priority_camera_applied_sequence = 0;
    g_priority_camera_applied_world_generation = 0;
    g_priority_camera_applied_resource_generation = 0;
    g_chunk_publication_worker_gate.disable();
    g_chunk_publication_worker.start(
        renderer::scene_async::ChunkPublicationWorkerConfig{
            &g_scene_commit_mutex,
            chunk_publication_worker_has_work,
            chunk_publication_worker_can_publish,
            chunk_publication_worker_publish_once,
            chunk_publication_worker_report_error,
            std::chrono::microseconds(500)});
    if (g_native_device_blocked_for_workers.load(std::memory_order_acquire)
        || !g_chunk_publication_worker_gate.enable_if_no_failure()) {
        g_chunk_publication_worker_gate.disable();
    }
    log_line("NATIVE_RENDERER_CHUNK_PUBLICATION_WORKER_START mode=independent-scene-commit");
}

void stop_chunk_publication_worker() {
    g_chunk_publication_worker_gate.disable();
    g_chunk_publication_worker.stop();
}

FrameSnapshotDispatchResult dispatch_frame_snapshot_packet(
    const std::uint8_t* raw,
    const R2PacketHeader& header) {
    const std::uint8_t* payload = raw + header.headerBytes;
    const R2FrameSnapshot snapshot = renderer::seam::packet_copy_from<R2FrameSnapshot>(payload);
    FrameSnapshotDispatchResult result{};
    update_present_camera(
        snapshot.cameraOrigin[0],
        snapshot.cameraOrigin[1],
        snapshot.cameraOrigin[2],
        snapshot.viewMatrix,
        snapshot.fovDegrees,
        snapshot.aspectRatio,
        static_cast<jlong>(std::min<uint64_t>(snapshot.frameId, static_cast<uint64_t>(std::numeric_limits<jlong>::max()))),
        "render-frame-minecraft",
        true);
    result.admitted = true;
    result.action = "admit-frame-snapshot";
    result.frame_id = snapshot.frameId;
    result.viewport_width = static_cast<int>(snapshot.viewportWidth);
    result.viewport_height = static_cast<int>(snapshot.viewportHeight);
    return result;
}

#include "frame/minecraft_frame_facts_dispatch.inl"

void note_world_frame_skipped(std::string_view reason) noexcept {
    g_world_frames.skipped.fetch_add(1, std::memory_order_relaxed);
    try {
        const auto found = g_world_frames.skip_reasons.find(reason);
        if (found != g_world_frames.skip_reasons.end()) {
            ++found->second;
        } else {
            g_world_frames.skip_reasons.emplace(std::string(reason), 1);
        }
    } catch (...) {
    }
}

// One WORLD beginFrame. Leaving without a recorded frame counts one skip under
// the reason the frame left in g_present_trace_last_error, or
// "begin-frame-failed" when it leaves by exception.
class WorldFrameBegin {
public:
    WorldFrameBegin() noexcept : exceptions_(std::uncaught_exceptions()) {
        if (g_world_frames.awaiting_present) {
            g_world_frames.awaiting_present = false;
            note_world_frame_skipped("present-not-called");
        }
        g_world_frames.begun.fetch_add(1, std::memory_order_relaxed);
    }
    WorldFrameBegin(const WorldFrameBegin&) = delete;
    WorldFrameBegin& operator=(const WorldFrameBegin&) = delete;
    ~WorldFrameBegin() {
        if (recorded_) {
            g_world_frames.awaiting_present = true;
        } else if (std::uncaught_exceptions() > exceptions_) {
            note_world_frame_skipped("begin-frame-failed");
        } else {
            note_world_frame_skipped(g_present_trace_last_error.empty()
                ? std::string_view("begin-frame-skipped")
                : std::string_view(g_present_trace_last_error));
        }
    }
    void recorded(
        const renderer::scene::CommittedSceneGeneration& scene,
        bool traces_every_ready_section) noexcept {
        recorded_ = true;
        g_world_frames.recorded_world_generation = scene.world_generation;
        g_world_frames.recorded_scene_generation = scene.scene_generation;
        g_world_frames.recorded_traces_every_ready_section = traces_every_ready_section;
    }

private:
    int exceptions_ = 0;
    bool recorded_ = false;
};

// present() for the frame the last beginFrame recorded: exactly one submit or
// one skip, "present-failed" when it leaves any other way.
class WorldFramePresent {
public:
    WorldFramePresent() noexcept
        : pending_(std::exchange(g_world_frames.awaiting_present, false)) {}
    WorldFramePresent(const WorldFramePresent&) = delete;
    WorldFramePresent& operator=(const WorldFramePresent&) = delete;
    ~WorldFramePresent() {
        skipped("present-failed");
    }
    // A frame that left trace-ready sections out of its TLAS cannot tell
    // which, so it ends no visibility wait.
    void submitted() noexcept {
        if (pending_) {
            pending_ = false;
            g_world_frames.submitted.fetch_add(1, std::memory_order_relaxed);
            if (g_world_frames.recorded_traces_every_ready_section) {
                g_section_visible_latency.frame_submitted(
                    g_world_frames.recorded_world_generation,
                    g_world_frames.recorded_scene_generation,
                    std::chrono::steady_clock::now());
            }
        }
    }
    void skipped(std::string_view reason) noexcept {
        if (pending_) {
            pending_ = false;
            note_world_frame_skipped(reason);
        }
    }

private:
    bool pending_ = false;
};

} // namespace

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_initPaths(JNIEnv* env, jclass, jstring game_dir, jstring runtime_dir) {
    std::scoped_lock lock(g_mutex);
    try {
        g_game_dir = jstring_to_string(env, game_dir);
        const std::filesystem::path runtime = jstring_to_string(env, runtime_dir);
        renderer::diag::engine_log_open(runtime);
        g_fault_record_dir = runtime / "logs";
        g_last_error.clear();
        g_material_features_path = runtime / "material-features";
        g_remembered_material_features = read_remembered_material_features();
        g_material_features.store(g_remembered_material_features, std::memory_order_relaxed);
        log_line("NATIVE_RENDERER_NATIVE_PATHS gameDir=" + g_game_dir.string() + " runtimeDir=" + runtime.string());
        log_line("NATIVE_RENDERER_ALLOCATOR " + renderer::native_allocator_report());
    } catch (const std::exception& e) {
        if (g_initialized && g_present_available) {
            mark_native_device_blocked(std::string("initPaths failed: ") + e.what());
        } else {
            set_error(e.what());
        }
        throw_java(env, e.what());
    } catch (...) {
        if (g_initialized && g_present_available) {
            mark_native_device_blocked("initPaths failed: unknown error");
        } else {
            set_error("initPaths failed");
        }
        throw_java(env, "initPaths failed");
    }
}

// Host composite (GOAL.md): Minecraft keeps its window, swapchain and
// present; the renderer traces into a ring of host_width x host_height images
// that Minecraft composites into its frame.
void init_renderer_locked(
    JNIEnv* env,
    std::int32_t host_width,
    std::int32_t host_height) {
    try {
        if (g_initialized) {
            return;
        }
        require_native_device_not_blocked("initRenderer");
        g_chunk_publication_worker_gate.reset();
        g_present_context.window_width = std::max<std::int32_t>(1, host_width);
        g_present_context.window_height = std::max<std::int32_t>(1, host_height);

        // Shared device (GOAL.md): Minecraft created the only instance and
        // device through the renderer merge; adopt them, its queue and ours.
        const renderer::device::SharedDeviceRecord shared_device =
            renderer::device::shared_device_record();
        if (shared_device.instance == VK_NULL_HANDLE
            || shared_device.device == VK_NULL_HANDLE) {
            throw std::runtime_error(shared_device.error.empty()
                ? std::string("shared-device-missing: Minecraft's Vulkan device was not "
                    "created through the renderer merge")
                : "shared-device-missing: " + shared_device.error);
        }
        const renderer::device::DeviceInitResult device_result =
            renderer::device::adopt_shared_device_context(
                g_device_context,
                shared_device);
        apply_device_init_result(device_result);
        {
            renderer::rtxpt::RtxptDeviceInfo rtxpt_info{};
            rtxpt_info.instance = shared_device.instance;
            rtxpt_info.physical_device = shared_device.physical_device;
            rtxpt_info.device = shared_device.device;
            rtxpt_info.queue = g_device_context.queue;
            rtxpt_info.queue_family = g_device_context.queue_family;
            rtxpt_info.instance_extensions = shared_device.instance_extensions;
            rtxpt_info.device_extensions = shared_device.device_extensions;
            rtxpt_info.log_line = &renderer::diag::engine_log_line;
            g_rtxpt_device = renderer::rtxpt::create_rtxpt_device(rtxpt_info);
            log_line(g_rtxpt_device.device
                ? "RTXPT_NVRHI state=ready deviceExtensions=" + std::to_string(rtxpt_info.device_extensions.size())
                : "RTXPT_NVRHI state=absent reason=" + g_rtxpt_device.error);
        }
        renderer::ngx::rr_init(
            shared_device.instance,
            shared_device.instance_api_version,
            shared_device.physical_device,
            shared_device.device,
            shared_device.dlss_rr_extensions);
        renderer::device::GpuAllocatorCreateInfo allocator_info{};
        allocator_info.instance = shared_device.instance;
        allocator_info.physical_device = shared_device.physical_device;
        allocator_info.device = shared_device.device;
        allocator_info.api_version = shared_device.instance_api_version;
        allocator_info.get_instance_proc_addr = &vkGetInstanceProcAddr;
        allocator_info.get_device_proc_addr = &vkGetDeviceProcAddr;
        allocator_info.memory_budget_extension = shared_device.memory_budget;
        allocator_info.scratch_alignment =
            g_device_context.accel_properties.minAccelerationStructureScratchOffsetAlignment;
        // A quarter of the device-local heap for the sections from the start:
        // 8 GB on a 32 GB card, of the 7.6-12 GB a world at RD32 filled.
        allocator_info.section_reserve_share = 0.25f;
        g_gpu_allocator = renderer::device::create_gpu_allocator(allocator_info).release();
        g_device_context.allocator = g_gpu_allocator;
        if (g_device_context.cmd_write_buffer_marker != nullptr) {
            // System memory, not the card's: the host still reads it after a loss.
            renderer::device::GpuBufferDesc marker_desc{};
            marker_desc.size = renderer::device::kGpuMarkerSlots * sizeof(std::uint32_t);
            marker_desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            marker_desc.properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            try {
                g_gpu_marker_buffer = g_gpu_allocator->create_buffer(marker_desc);
            } catch (...) {
                g_gpu_marker_buffer = {};
            }
            renderer::device::start_gpu_markers(
                g_device_context.cmd_write_buffer_marker, g_gpu_marker_buffer.buffer, g_gpu_marker_buffer.mapped);
        }
        log_line(
            g_device_context.cmd_write_buffer_marker != nullptr && g_gpu_marker_buffer.mapped != nullptr
                ? "GPU_MARKERS on"
                : "GPU_MARKERS off");
        g_gpu_memory_budget_last_refresh = {};
        refresh_gpu_memory_budget_if_due();
        if (!g_device_context.memory_budget.valid) {
            throw std::runtime_error("scene-residency-gpu-budget-unavailable");
        }
        g_native_section_proxy_store.configure_allocator(g_gpu_allocator);
        ensure_command_pool();
        create_frame_objects();
        start_frame_retire_thread();
        create_host_composite_semaphore();
        create_texture_uploads();
        start_rtxpt_precompile();
        prewarm_world_rt_pipeline_cache();
        check(renderer::present::create_composite_pipeline(g_present_context, g_device_context.device),
            "vkCreateGraphicsPipelines host composite");
        start_section_palette_admission_worker();
        renderer::scene_async::SceneResidencyGpuLaneConfig residency_config{};
        residency_config.physical_device = g_device_context.physical_device;
        residency_config.device = g_device_context.device;
        residency_config.queue = g_device_context.build_queue;
        residency_config.queue_family = g_device_context.queue_family;
        // One pooled submission records several BLAS builds with disjoint
        // scratch ranges. Three timeline-safe pool slots bound concurrency and
        // eliminate per-section command/staging/scratch allocation churn. A
        // batch's builds show in a frame's time. The sizes were set where a
        // batch queued behind the frame in flight: in batches of 32 a section
        // built in ~10 us of GPU instead of ~38 in batches of 8 (progress log,
        // 2026-10-04). On the build queue a batch time-slices the one engine
        // with the trace and the host's composite instead (device/
        // shared_device.cpp, merge_queues). So about one batch a frame, an
        // eighth of a second's work ahead: chunks arrive in ticks, 50 ms apart,
        // and spread over the frames between. A burst (a teleport brought
        // 27,000 sections a second) takes batches of up to 256, 5 ms of GPU,
        // which at 96 a frame left the terrain with holes for a second.
        residency_config.batch_backlog_share = 12;
        residency_config.smallest_batch_size = 8;
        residency_config.batch_interval_micros = 10'000;
        residency_config.max_batch_size = 256;
        residency_config.max_in_flight_batches = 3;
        // A world's load grows each slot's staging to 128 MB and its scratch
        // to 32 MB within its first second, freeing and allocating each
        // anew at every doubling while the screen's frames run; made at the
        // start, they are not.
        residency_config.slot_staging_bytes = 128ull * 1024ull * 1024ull;
        residency_config.slot_scratch_bytes = 32ull * 1024ull * 1024ull;
        residency_config.max_in_flight_slots = 768;
        residency_config.max_batch_primitive_count = 8ull * 1024ull * 1024ull;
        residency_config.max_batch_vertex_upload_bytes = 256ull * 1024ull * 1024ull;
        residency_config.max_in_flight_primitive_count = 24ull * 1024ull * 1024ull;
        residency_config.max_in_flight_vertex_upload_bytes =
            768ull * 1024ull * 1024ull;
        residency_config.gpu_timestamps_available =
            g_device_context.gpu_timestamps_available;
        residency_config.gpu_timestamp_period_ns =
            g_device_context.gpu_timestamp_period_ns;
        residency_config.acceleration_structure_scratch_alignment =
            g_device_context.accel_properties.minAccelerationStructureScratchOffsetAlignment;
        residency_config.opacity_micromap = shared_device.opacity_micromap;
        if (shared_device.opacity_micromap && g_device_context.cmd_build_micromaps != nullptr) {
            residency_config.create_micromap = g_device_context.create_micromap;
            residency_config.get_micromap_build_sizes = g_device_context.get_micromap_build_sizes;
            residency_config.cmd_build_micromaps = g_device_context.cmd_build_micromaps;
            residency_config.opacity_micromap_max_level = std::min(
                g_device_context.opacity_micromap_max_level, renderer::scene::kSectionOpacityMicromapMaxLevel);
        }
        residency_config.one_time_command_wait_timeout_ns =
            k_one_time_command_wait_timeout_ns;
        residency_config.mark_device_blocked = gpu_runtime_mark_device_blocked;
        residency_config.log_line = gpu_runtime_log_line;
        residency_config.terminal_blocked = scene_residency_terminal_blocked;
        residency_config.queue_submit_mutex = &g_vulkan_queue_mutex;
        residency_config.device_terminal_mutex = &g_device_terminal_mutex;
        residency_config.create_acceleration_structure =
            g_vkCreateAccelerationStructureKHR;
        residency_config.get_acceleration_structure_build_sizes =
            g_vkGetAccelerationStructureBuildSizesKHR;
        residency_config.cmd_build_acceleration_structures =
            g_vkCmdBuildAccelerationStructuresKHR;
        residency_config.get_acceleration_structure_device_address =
            g_vkGetAccelerationStructureDeviceAddressKHR;
        residency_config.destroy_context = section_gpu_destroy_context();
        g_scene_residency_lane.start(residency_config);
        create_swapchain();
        prewarm_world_rt_frame_resource_pool_for_current_swapchain();
        g_present_available = true;

        {
            const std::scoped_lock scene_lock(g_scene_commit_mutex);
            publish_committed_native_section_proxy_scene_locked();
        }
        g_texture_lod_bias.store(std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed);
        g_initialized = true;
        start_chunk_publication_worker();
        g_prague_sky_loader.start(
            renderer::sky::prague_sky_dataset_path(),
            g_gpu_allocator,
            g_device_context.device,
            renderer::frame::world_rt_sun_xyz_above_atmosphere());
        g_last_error.clear();
        log_line("ONE_WINDOW_VULKAN_INIT_OK device=" + g_device_context.device_name + " api=" + g_vulkan_api + " swapchain=" + g_present_context.swapchain_format_name);
        log_line(
            "NATIVE_RENDERER_DEVICE_FAULT available="
            + std::string(g_device_context.get_device_fault_info != nullptr ? "Y" : "n"));
        log_line(renderer::device::renderer_capabilities_summary(device_result.capabilities));
    } catch (const std::exception& e) {
        const std::string error = e.what();
        abandon_uncommitted_renderer_init(error);
        throw_java(env, error);
    } catch (...) {
        abandon_uncommitted_renderer_init("initRendererHost failed");
        throw_java(env, "initRendererHost failed");
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_initRendererHost(
    JNIEnv* env,
    jclass,
    jint width,
    jint height) {
    std::scoped_lock lock(g_mutex);
    init_renderer_locked(env, width, height);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_setOutputOptions(JNIEnv* env, jclass, jobject block) {
    try {
        if (block == nullptr || env->GetDirectBufferCapacity(block) != static_cast<jlong>(sizeof(renderer::present::OutputControls))) return JNI_FALSE;
        const auto* bytes = env->GetDirectBufferAddress(block);
        if (bytes == nullptr) return JNI_FALSE;
        renderer::present::OutputControls controls;
        std::memcpy(&controls, bytes, sizeof(controls));
        for (const auto* record : {&controls.tone, &controls.contrast, &controls.colour, &controls.adaptive,
                &controls.background, &controls.shoulder, &controls.source, &controls.psychov32,
                &controls.psychov32_response, &controls.psychov35}) {
            for (float value : *record) if (!std::isfinite(value)) return JNI_FALSE;
        }
        if (controls.tone[0] < 1 || controls.tone[0] > 10000.0f / 203.0f) return JNI_FALSE;
        if (!renderer::present::psychov_controls_valid(controls)) return JNI_FALSE;
        std::scoped_lock lock(g_mutex);
        if (!g_initialized) return JNI_FALSE;
        const int version = static_cast<int>(controls.psychov32[0]);
        const bool switched = controls.psychov32[0] != g_present_context.composite_controls.psychov32[0];
        g_present_context.composite_controls = controls;
        // A version's pipelines are optional: without them PsychoV31 shows.
        if (!renderer::present::set_composite_psychov(g_present_context, g_device_context.device, version)
            && switched) {
            log_line("PSYCHOV_UNAVAILABLE version=" + std::to_string(version) + " reason=pipeline shown=PsychoV31");
        }
        renderer::present::dxgi_set_peak(controls.tone[0]);
        return JNI_TRUE;
    } catch (...) { return JNI_FALSE; }
}

// The settings packet (contracts/include/r2/r2_settings.h): applied whole or
// refused, logged with the reason; the next frame uses it.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_setRendererSettings(
    JNIEnv* env, jclass, jobject packet, jint bytes) {
    try {
        if (packet == nullptr || bytes < 0 || env->GetDirectBufferCapacity(packet) < bytes) {
            return JNI_FALSE;
        }
        const auto* data = static_cast<const std::uint8_t*>(env->GetDirectBufferAddress(packet));
        if (data == nullptr) {
            return JNI_FALSE;
        }
        // Validation and the derived white balance and emitter colours run
        // outside the renderer mutex, which only the copy and the swap hold.
        // Java sends one packet at a time.
        renderer::seam::RendererSettings next = [] {
            std::scoped_lock lock(g_mutex);
            return g_renderer_settings;
        }();
        const char* refused = renderer::seam::apply_renderer_settings_packet(
            data, static_cast<std::size_t>(bytes), next);
        if (refused == nullptr) {
            std::scoped_lock lock(g_mutex);
            g_renderer_settings = next;
            (void)renderer::ngx::rr_request_model(next.rr_model);
        }
        if (refused != nullptr) {
            log_line(std::string("RENDERER_SETTINGS_REFUSED reason=") + refused);
            return JNI_FALSE;
        }
        const std::string changed = renderer::seam::changed_renderer_settings(data, static_cast<std::size_t>(bytes));
        if (!changed.empty()) {
            log_line("RENDERER_SETTINGS_CHANGED " + changed);
        }
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
    }
}

// Stores the request only, without the renderer mutex; beginFrame applies it.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_setRayReconstruction(JNIEnv*, jclass, jint quality) {
    return renderer::ngx::rr_request_quality(static_cast<std::int32_t>(quality)) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jfloat JNICALL
Java_renderer_client_nativebridge_RendererNative_textureLodBias(JNIEnv*, jclass) {
    return g_texture_lod_bias.load(std::memory_order_relaxed);
}

// Ray Reconstruction runs through OpenRR (ngx/openrr.h), which has one model:
// the menu hides NVIDIA's model choice.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_openRrServing(JNIEnv*, jclass) {
    return renderer::ngx::openrr::serving() ? JNI_TRUE : JNI_FALSE;
}

// Spectra Boost: our kernels in place of DLSS Frame Generation's where a rule
// knows theirs (present/dlssg_kernels.h). Any thread; the next launch takes it.
extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setBoost(JNIEnv*, jclass, jboolean on) {
    renderer::present::dlssg_kernels::boost(on == JNI_TRUE);
}

// Indexed by RendererNative.BOOST_*: present/dlssg_kernels.h's BoostCounts.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_boostCounts(JNIEnv* env, jclass) {
    try {
        const renderer::present::dlssg_kernels::BoostCounts frame_generation =
            renderer::present::dlssg_kernels::boost_counts();
        const jlong values[] = {frame_generation.ready, frame_generation.named, frame_generation.modules,
            frame_generation.refused ? 1 : 0, frame_generation.unhooked ? 1 : 0,
            static_cast<jlong>(frame_generation.launches), static_cast<jlong>(frame_generation.substituted),
            static_cast<jlong>(frame_generation.kept)};
        jlongArray result = env->NewLongArray(static_cast<jsize>(std::size(values)));
        if (result != nullptr) {
            env->SetLongArrayRegion(result, 0, static_cast<jsize>(std::size(values)), values);
        }
        return result;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_setHostOutputHdr(JNIEnv*, jclass, jboolean hdr, jfloat peak) {
    try {
        std::scoped_lock lock(g_mutex);
        return g_initialized && renderer::present::set_composite_hdr(g_present_context,
            g_device_context.physical_device, g_device_context.device, hdr == JNI_TRUE, peak)
            ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

// Ray Reconstruction's feature for the window's size and the setting, made
// where no frame is recorded (worldLoadingFrame), so that a load's first
// traced frame does not make it (49 ms of its 279 at 4K, 12-04): at the title
// screen once the window has kept its size for a second, so that one dragged
// through sizes makes none, and as a world opens.
void prepare_ray_reconstruction() {
    static VkExtent2D seen{};
    static std::chrono::steady_clock::time_point seen_since{};
    const VkExtent2D output = g_present_context.swapchain_extent;
    const auto now = std::chrono::steady_clock::now();
    if (output.width != seen.width || output.height != seen.height) {
        seen = output;
        seen_since = now;
    }
    const bool settled = now - seen_since >= std::chrono::seconds(1);
    if (output.width == 0 || output.height == 0 || !(settled || g_world_loading.load(std::memory_order_relaxed))
        || renderer::present::present_frame_recorded(g_frame_submit_context)
        || !renderer::ngx::rr_wants_feature(output)) {
        return;
    }
    const auto started = std::chrono::steady_clock::now();
    renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
    const VkCommandBuffer cmd = renderer::device::begin_one_time_commands(runtime);
    const bool made = renderer::ngx::rr_prepare(cmd, output);
    renderer::device::end_one_time_commands(runtime, cmd, "vkQueueSubmit ray reconstruction feature");
    if (made) {
        log_line("DLSS_RR_FEATURE_PREPARED output=" + std::to_string(output.width) + "x"
            + std::to_string(output.height) + " micros=" + std::to_string(elapsed_micros(started)));
    }
}

// What the first traced frame would make, once Ray Reconstruction (if on) has its
// feature for the output, whose render extent the frame traces at: the frame
// resource pool at the frame's shape, which start-up prewarmed before Ray
// Reconstruction was made, and RTXPT's images at the render extent.
void prepare_first_traced_frame() {
    const VkExtent2D output = g_present_context.swapchain_extent;
    if (output.width == 0 || output.height == 0
        || renderer::present::present_frame_recorded(g_frame_submit_context)
        || renderer::ngx::rr_wants_feature(output)) {
        return;
    }
    if (g_world_rt_frame_resource_prewarm_deferred
        || present_trace_resource_shape() != g_world_rt_frame_resource_prewarm_shape) {
        prewarm_world_rt_frame_resource_pool_for_current_swapchain();
    }
    if (g_rtxpt_frame.ready()) {
        const VkExtent2D render = present_trace_render_extent();
        renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
        (void)g_rtxpt_frame.prepare_extent(runtime, render.width, render.height);
    }
}

// Vanilla's weather falls in this frame (VanillaWeatherPass.java): the frame
// keeps its depth for the composite.
// What beginFrame does for the world's streaming: a resource pack list applied,
// the memory budget, the camera the sections are ranked by, and what is retired;
// and RTXPT made in the settings' mode once its pipelines are compiled
// (start_rtxpt_precompile), so that the first traced frame does not make it.
// While the world loader holds its screen, and at each frame without a world
// (RendererClient.frameStart): the title screen's apply the pack list, whose
// models the asset prewarm then resolves, and make RTXPT, ahead of a load; a
// world opening streams its scene in before it connects (RegionRead.open).
// True while the pipelines still compile. Never throws to Java.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_worldLoadingFrame(JNIEnv*, jclass) {
    try {
        std::scoped_lock lock(g_mutex);
        consume_chunk_publication_worker_failure();
        if (!g_initialized || !g_present_available || g_native_device_blocked) {
            return JNI_FALSE;
        }
        apply_pending_source_manifest();
        refresh_gpu_memory_budget_if_due();
        log_terrain_pipeline_if_due();
        hand_retired_gpu_owners_to_retire_thread();
        publish_priority_camera();
        cleanup_pending_one_time_command_submissions(false);
        prepare_ray_reconstruction();
        if (rtxpt_precompiling()) {
            return JNI_TRUE;
        }
        follow_path_tracer_setting();
        prepare_first_traced_frame();
    } catch (const renderer::device::VulkanDeviceLostError& error) {
        mark_native_device_blocked(error.what());
    } catch (const std::exception& error) {
        log_line(std::string("WORLD_LOADING_FRAME_FAILED error=") + error.what());
    } catch (...) {
        log_line("WORLD_LOADING_FRAME_FAILED");
    }
    return JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setWorldWarming(JNIEnv*, jclass, jboolean warming) {
    g_world_warming.store(warming == JNI_TRUE, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setWorldLoading(JNIEnv*, jclass, jboolean loading) {
    g_world_loading.store(loading == JNI_TRUE, std::memory_order_relaxed);
    g_scene_residency_lane.set_flat_out(loading == JNI_TRUE);
}

// The world's region files, for columns to be read from where the game's own server
// keeps them (scene_async/region_column_reader.h). False until native can: the world's
// session has to be the one given, and the block states known.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_beginRegionRead(
    JNIEnv* env,
    jclass,
    jstring region_dir,
    jstring dimension,
    jint min_section_y,
    jint section_count,
    jint sea_level,
    jboolean has_ceiling,
    jint data_version,
    jobjectArray biome_names,
    jlong world_generation) {
    try {
        std::shared_ptr<const renderer::seam::DecodedBlockStateRegistry> registry =
            g_section_palette_admission_lane.block_state_registry();
        if (registry == nullptr || region_dir == nullptr || dimension == nullptr || biome_names == nullptr
            || g_world_session_generation.load(std::memory_order_acquire)
                != static_cast<std::uint64_t>(world_generation)) {
            return JNI_FALSE;
        }
        renderer::scene_async::RegionColumnReader::World world{};
        const jchar* path = env->GetStringChars(region_dir, nullptr);
        if (path == nullptr) {
            return JNI_FALSE;
        }
        world.region_dir = std::filesystem::path(std::u16string(
            reinterpret_cast<const char16_t*>(path), static_cast<std::size_t>(env->GetStringLength(region_dir))));
        env->ReleaseStringChars(region_dir, path);
        world.chunks.dimension_id_hash = fnv64_string(k_fnv64_offset, jstring_to_string(env, dimension));
        world.chunks.min_section_y = min_section_y;
        world.chunks.section_count = section_count;
        world.chunks.sea_level = sea_level;
        world.chunks.has_ceiling = has_ceiling == JNI_TRUE;
        world.chunks.data_version = data_version;
        world.world_generation = static_cast<std::uint64_t>(world_generation);
        world.registry = std::move(registry);
        const jsize biomes = env->GetArrayLength(biome_names);
        world.biomes.reserve(static_cast<std::size_t>(biomes));
        for (jsize i = 0; i < biomes; ++i) {
            const auto name = static_cast<jstring>(env->GetObjectArrayElement(biome_names, i));
            world.biomes.push_back(jstring_to_string(env, name));
            env->DeleteLocalRef(name);
        }
        g_region_column_reader.begin(std::move(world));
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_regionReadView(
    JNIEnv*, jclass, jint center_x, jint center_z, jint radius) {
    try {
        g_region_column_reader.view(center_x, center_z, radius);
    } catch (...) {
    }
}

// {asked for and not read, read, not on disk, still being generated, left to the
// server, packets that found a read column as read, that had to correct one, sections
// corrected}.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_regionReadCounts(JNIEnv* env, jclass) {
    jlong values[8]{};
    try {
        const auto reader = g_region_column_reader.counts();
        const renderer::scene::TerrainStoreCounts store = g_terrain_store.counts();
        values[0] = static_cast<jlong>(reader.pending);
        values[1] = static_cast<jlong>(reader.read);
        values[2] = static_cast<jlong>(reader.absent);
        values[3] = static_cast<jlong>(reader.not_full);
        values[4] = static_cast<jlong>(reader.unreadable);
        values[5] = static_cast<jlong>(store.read_columns_confirmed);
        values[6] = static_cast<jlong>(store.read_columns_corrected);
        values[7] = static_cast<jlong>(store.read_sections_corrected);
    } catch (...) {
    }
    jlongArray result = env->NewLongArray(8);
    if (result != nullptr) {
        env->SetLongArrayRegion(result, 0, 8, values);
    }
    return result;
}

// How many columns of vanilla's view of (x, z) the terrain store holds, from whichever
// source, or -1.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_terrainColumnsHeld(
    JNIEnv* env, jclass, jstring dimension, jint center_x, jint center_z, jint radius) {
    try {
        return static_cast<jint>(g_terrain_store.view_columns(
            fnv64_string(k_fnv64_offset, jstring_to_string(env, dimension)), center_x, center_z, radius).held);
    } catch (...) {
        return -1;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setHostWeatherWanted(JNIEnv*, jclass, jboolean wanted) {
    g_host_weather_wanted.store(wanted == JNI_TRUE, std::memory_order_relaxed);
}

// Around Minecraft's own submits, presents and idles (renderer.mixin.*LockMixin):
// its queue carries the renderer's bake and frame too (device/device_context.h),
// and Vulkan wants every such call on a queue externally synchronized with the
// others, from whichever thread. True when the queue-submit mutex is held; the
// caller then unlocks it on the same thread.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_lockHostQueue(JNIEnv*, jclass) {
    try {
        g_vulkan_queue_mutex.lock();
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_unlockHostQueue(JNIEnv*, jclass) {
    try {
        g_vulkan_queue_mutex.unlock();
    } catch (...) {
    }
}

// Both images have the same format, size and orientation. This command buffer
// executes after vanilla's world draws, before any screen-space UI. Keep the
// main target in GENERAL outside the copy, as RenderPearl expects.
static void capture_outlined_world(VkCommandBuffer cmd, VkImage main, VkImage world,
    std::uint32_t width, std::uint32_t height) noexcept {
    VkImageMemoryBarrier2 src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    src.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    src.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    src.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    src.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    src.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    src.srcQueueFamilyIndex = src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    src.image = main;
    src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageMemoryBarrier2 dst = src;
    // Wait for the previous present's read, then discard the old snapshot.
    dst.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    dst.srcAccessMask = VK_ACCESS_2_NONE;
    dst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    dst.image = world;
    const auto transition = [&] {
        const VkImageMemoryBarrier2 barriers[] = {src, dst};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = barriers;
        vkCmdPipelineBarrier2(cmd, &dep);
    };
    transition();
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {width, height, 1};
    vkCmdCopyImage(cmd, main, src.newLayout, world, dst.newLayout, 1, &region);
    src.oldLayout = src.newLayout;
    src.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    src.srcStageMask = dst.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    src.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    src.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    src.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    dst.oldLayout = dst.newLayout;
    dst.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dst.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    dst.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    dst.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    transition();
}

// The host target is RGBA8_UNORM or RGBA16F, bottom-up and GENERAL outside this draw.
// Return the existing trace wait/composite_done signal pair for the host submit, and
// 1 if the traced depth went into the main depth texture: given its image and view
// (D32, GENERAL), and clip_a + clip_b / d the depth Minecraft projects at a distance d.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_recordHostComposite(
    JNIEnv* env, jclass, jlong command_buffer, jlong after_blocks, jlong destination_image,
    jlong destination_view, jint destination_width, jint destination_height,
    jlong depth_image, jlong depth_view, jfloat clip_a, jfloat clip_b) {
    const auto failed = [] {
        renderer::present::dxgi_set_frame_source(nullptr);
        g_host_composite_failed_count.fetch_add(1, std::memory_order_relaxed);
        return static_cast<jlongArray>(nullptr);
    };
    try {
        std::scoped_lock lock(g_mutex);
        auto& host = g_present_context.host;
        // Even with a responsive GUI the world can stop advancing. Never
        // keep feeding an old trace into the composite or frame generation.
        if (!g_initialized || !host.latest_valid
            || (host.latest_retire_value == g_frame_generation_last_composited
                && monotonic_seconds() - g_last_fresh_composite > 0.5)) {
            renderer::present::dxgi_set_frame_source(nullptr);
            return nullptr;
        }
        if (g_native_device_blocked
            || host.latest_image >= g_present_context.swapchain_images.size()
            || host.latest_retire_value == 0 || host.composite_done == VK_NULL_HANDLE
            || g_present_context.composite_pipeline == VK_NULL_HANDLE
            || command_buffer == 0 || destination_image == 0 || destination_view == 0
            || destination_width <= 0 || destination_height <= 0) {
            return failed();
        }
        auto& source = g_present_context.swapchain_images[host.latest_image];
        if (source.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            || source.composite_set == VK_NULL_HANDLE) {
            return failed();
        }
        std::uint64_t completed = 0;
        if (vkGetSemaphoreCounterValue(g_device_context.device, host.composite_done, &completed) != VK_SUCCESS) {
            return failed();
        }
        const std::uint64_t composite_value = host.composite_done_next_value + 1;
        const bool weather_depth = depth_image != 0 && depth_view != 0
            && g_present_context.weather_depth_pipeline != VK_NULL_HANDLE
            && source.frame_generation_valid && source.weather_depth_set != VK_NULL_HANDLE;
        const jlong values[5] = {
            static_cast<jlong>(reinterpret_cast<std::uintptr_t>(g_frame_submit_context.frame_retire_timeline)),
            static_cast<jlong>(host.latest_retire_value),
            static_cast<jlong>(reinterpret_cast<std::uintptr_t>(host.composite_done)),
            static_cast<jlong>(composite_value),
            weather_depth ? 1 : 0};
        // Allocate the return packet before recording or publishing a signal.
        jlongArray result = env->NewLongArray(5);
        if (result == nullptr) {
            env->ExceptionClear();
            return failed();
        }
        env->SetLongArrayRegion(result, 0, 5, values);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return failed();
        }
        const auto cmd = reinterpret_cast<VkCommandBuffer>(command_buffer);
        const auto query = renderer::frame::begin_composite_gpu_timestamps(
            g_frame_gpu_timestamps, g_device_context.device, cmd, completed, composite_value);
        // DLSS Frame Generation (present/streamline.h): the composite also
        // writes the world alone, before Minecraft's hand and HUD, and hands
        // the presenter the frame's depth, motion and camera. A ring image
        // shown again has no new motion, so no frame is generated from it.
        const renderer::present::DxgiHudlessTarget world = g_present_context.composite_hudless_pipeline != VK_NULL_HANDLE
            ? renderer::present::dxgi_hudless_target(static_cast<std::uint32_t>(destination_width),
                static_cast<std::uint32_t>(destination_height), g_present_context.composite_format,
                &wait_host_composite_done, composite_value)
            : renderer::present::DxgiHudlessTarget{};
        const bool fresh = host.latest_retire_value != g_frame_generation_last_composited;
        g_frame_generation_last_composited = host.latest_retire_value;
        if (fresh) g_last_fresh_composite = monotonic_seconds();
        if (world.view != VK_NULL_HANDLE && fresh && source.frame_generation_valid) {
            renderer::present::DxgiFrameSource frame_source{};
            frame_source.depth = source.frame_generation_depth.image;
            frame_source.motion = source.frame_generation_motion.image;
            frame_source.render = source.frame_generation_extent;
            frame_source.camera = source.frame_generation_camera;
            renderer::present::dxgi_set_frame_source(&frame_source);
        } else {
            renderer::present::dxgi_set_frame_source(nullptr);
        }
        // The deferred snapshot replaces the MRT write, so it can never be
        // sampled before it contains the block's vanilla, depth-tested lines.
        const bool capture_blocks = after_blocks != 0 && weather_depth && fresh && world.view != VK_NULL_HANDLE;
        const bool dual_target = world.view != VK_NULL_HANDLE && !capture_blocks;
        if (capture_blocks) {
            capture_outlined_world(reinterpret_cast<VkCommandBuffer>(after_blocks),
                reinterpret_cast<VkImage>(destination_image), world.image, destination_width, destination_height);
        }
        std::array<VkImageMemoryBarrier2, 2> barriers{};
        VkImageMemoryBarrier2& barrier = barriers[0];
        barrier = VkImageMemoryBarrier2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = reinterpret_cast<VkImage>(destination_image);
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        // The world target's last read was the previous frame's present
        // draw; its contents are discarded.
        barriers[1] = barrier;
        barriers[1].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barriers[1].srcAccessMask = VK_ACCESS_2_NONE;
        barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[1].image = world.image;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = dual_target ? 2u : 1u;
        dependency.pImageMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(cmd, &dependency);

        std::array<VkRenderingAttachmentInfo, 2> attachments{};
        for (VkRenderingAttachmentInfo& attachment : attachments) {
            attachment = VkRenderingAttachmentInfo{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        attachments[0].imageView = reinterpret_cast<VkImageView>(destination_view);
        attachments[1].imageView = world.view;
        const VkRect2D area{{0, 0}, {static_cast<std::uint32_t>(destination_width), static_cast<std::uint32_t>(destination_height)}};
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = area;
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = dual_target ? 2u : 1u;
        rendering.pColorAttachments = attachments.data();
        vkCmdBeginRendering(cmd, &rendering);
        const VkViewport viewport{0, 0, static_cast<float>(destination_width), static_cast<float>(destination_height), 0, 1};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &area);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dual_target
            ? g_present_context.composite_hudless_pipeline : g_present_context.composite_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            g_present_context.composite_pipeline_layout, 0, 1, &source.composite_set, 0, nullptr);
        // The dither turns with each composite (output_modes.hlsl, TriangularDither).
        renderer::present::OutputControls composite = g_present_context.composite_controls;
        composite.source[2] = static_cast<float>(g_host_composite_count % 65536u);
        // The eye has already run. The draw uses this slot for initial coverage.
        composite.source[3] = world.view != VK_NULL_HANDLE ? 0.0f : 1.0f;
        vkCmdPushConstants(cmd, g_present_context.composite_pipeline_layout,
            VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(composite), &composite);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        std::swap(barrier.oldLayout, barrier.newLayout);
        std::swap(barrier.srcStageMask, barrier.dstStageMask);
        std::swap(barrier.srcAccessMask, barrier.dstAccessMask);
        // The world target is sampled by the presenter's draw later in this
        // submit (dxgi_record_present).
        barriers[1].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barriers[1].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barriers[1].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barriers[1].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barriers[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier2(cmd, &dependency);
        if (weather_depth) {
            VkImageMemoryBarrier2 depth_barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            depth_barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            depth_barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            depth_barrier.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            depth_barrier.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            depth_barrier.oldLayout = depth_barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            depth_barrier.srcQueueFamilyIndex = depth_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depth_barrier.image = reinterpret_cast<VkImage>(depth_image);
            depth_barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkDependencyInfo depth_dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            depth_dependency.imageMemoryBarrierCount = 1;
            depth_dependency.pImageMemoryBarriers = &depth_barrier;
            vkCmdPipelineBarrier2(cmd, &depth_dependency);
            VkRenderingAttachmentInfo depth_attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            depth_attachment.imageView = reinterpret_cast<VkImageView>(depth_view);
            depth_attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo depth_rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
            depth_rendering.renderArea = area;
            depth_rendering.layerCount = 1;
            depth_rendering.pDepthAttachment = &depth_attachment;
            vkCmdBeginRendering(cmd, &depth_rendering);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &area);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_present_context.weather_depth_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                g_present_context.weather_depth_layout, 0, 1, &source.weather_depth_set, 0, nullptr);
            renderer::present::WeatherDepthPush push{};
            push.extent[0] = source.frame_generation_extent.width;
            push.extent[1] = source.frame_generation_extent.height;
            push.near_plane = k_rr_near_plane_blocks;
            push.clip_a = clip_a;
            push.clip_b = clip_b;
            vkCmdPushConstants(cmd, g_present_context.weather_depth_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(push), &push);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            std::swap(depth_barrier.srcStageMask, depth_barrier.dstStageMask);
            std::swap(depth_barrier.srcAccessMask, depth_barrier.dstAccessMask);
            vkCmdPipelineBarrier2(cmd, &depth_dependency);
        }
        renderer::frame::end_composite_gpu_timestamps(g_frame_gpu_timestamps, cmd, query);

        host.composite_done_next_value = composite_value;
        source.composite_done_value = composite_value;
        ++g_host_composite_count;
        return result;
    } catch (...) {
        return failed();
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_resize(JNIEnv*, jclass, jint width, jint height) {
    try {
        std::scoped_lock lock(g_mutex);
        renderer::present::on_window_resize(
            g_present_context,
            static_cast<std::int32_t>(width),
            static_cast<std::int32_t>(height),
            g_initialized && g_present_available);
        ++g_present_context.resize_count;
        log_line("NATIVE_RENDERER_NATIVE_RESIZE width=" + std::to_string(g_present_context.window_width)
            + " height=" + std::to_string(g_present_context.window_height));
    } catch (...) {
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_notifyWorldState(
    JNIEnv* env,
    jclass,
    jboolean in_world,
    jstring dimension,
    jstring state,
    jlong world_generation) {
    try {
        std::scoped_lock lock(g_mutex);
        const std::string previous_dimension = g_world_dimension;
        const uint64_t previous_world_generation = g_world_session_generation.load();
        const bool next_in_world = in_world == JNI_TRUE;
        if (next_in_world
            && world_generation > 0
            && previous_world_generation > 0
            && static_cast<std::uint64_t>(world_generation) < previous_world_generation) {
            const std::string error = "world-state-generation-regressed previous="
                + std::to_string(previous_world_generation)
                + " incoming="
                + std::to_string(static_cast<std::uint64_t>(world_generation));
            set_error(error);
            throw_java(env, error);
            return;
        }
        g_world_in_game = next_in_world;
        g_world_dimension = jstring_to_string(env, dimension);
        g_world_state = jstring_to_string(env, state);
        if (g_world_in_game && world_generation > 0) {
            g_world_session_generation.store(static_cast<uint64_t>(world_generation));
        } else if (!g_world_in_game) {
            const std::uint64_t tombstone_generation =
                previous_world_generation == std::numeric_limits<std::uint64_t>::max()
                    ? previous_world_generation
                    : previous_world_generation + 1;
            g_world_session_generation.store(std::max<std::uint64_t>(1, tombstone_generation));
        }
        const bool dimension_changed = g_world_dimension != previous_dimension;
        const bool generation_changed =
            g_world_session_generation.load() != previous_world_generation;
        const std::uint64_t dimension_hash = fnv64_string(k_fnv64_offset, g_world_dimension);
        // A trip within a session: the scene keeps what it holds of the dimension left
        // behind for the way back, the frame selects by dimension, and residency evicts
        // other dimensions first. What was under way for it finishes behind the
        // destination's work, whose newer camera ranks ahead (compare_terrain_work_rank).
        const bool trip = g_world_in_game && dimension_changed && !generation_changed
            && (g_terrain_store.holds_dimension(dimension_hash)
                || g_terrain_store.dimension_count() < k_dimensions_held);
        if (trip) {
            invalidate_render_frame_submission("dimension-change");
            invalidate_present_trace("dimension-change");
            g_section_visible_latency.clear();
            g_region_column_reader.end();
        } else if (!g_world_in_game || dimension_changed || generation_changed) {
            const char* reason =
                !g_world_in_game ? "leave-world"
                                 : (dimension_changed ? "dimension-change" : "session-change");
            const auto micros_since = [](const std::chrono::steady_clock::time_point since) {
                return std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - since).count());
            };
            auto step = std::chrono::steady_clock::now();
            invalidate_render_frame_submission(reason);
            // Clear old-world/old-dimension proxies so they neither linger in the budget nor
            // bleed into the new scene; the destination re-streams like the initial world load.
            invalidate_present_trace(reason);
            g_section_visible_latency.clear();
            std::string steps = "invalidate=" + micros_since(step);
            step = std::chrono::steady_clock::now();
            cancel_scene_transition_work(reason);
            steps += " cancel=" + micros_since(step);
            step = std::chrono::steady_clock::now();
            g_region_column_reader.end();
            steps += " reader=" + micros_since(step);
            step = std::chrono::steady_clock::now();
            g_section_palette_admission_lane.clear_world_authority();
            steps += " authority=" + micros_since(step);
            step = std::chrono::steady_clock::now();
            retire_all_native_section_proxies_on_world_change(reason);
            log_line("NATIVE_RENDERER_WORLD_CHANGE_MICROS " + steps + " retire=" + micros_since(step));
        }
        if (dimension_changed || generation_changed || !g_world_in_game) {
            const std::scoped_lock changes_lock(g_published_scene_changes.mutex);
            g_world_rt_scene_selection.select_dimension(g_world_in_game && !g_world_dimension.empty()
                ? renderer::seam::packet_dimension_hash_text(dimension_hash) : std::string());
            g_published_scene_changes.rebuild = true;
        }
        start_history_epoch(trip ? "trip" : "world-change");
        // A portal keeps the eye's adaptation; leaving the world, or a new
        // session in the same dimension, does not.
        if (!g_world_in_game || (generation_changed && !dimension_changed)) {
            ++g_eye_epoch;
        }
        // The next world's clock has nothing to do with this one's.
        g_history_day_time_known = false;
        log_line("NATIVE_RENDERER_NATIVE_WORLD_STATE inWorld=" + std::string(g_world_in_game ? "true" : "false")
            + " state=" + g_world_state
            + " dimension=" + g_world_dimension
            + " worldGeneration=" + std::to_string(g_world_session_generation.load()));
    } catch (const std::exception& e) {
        set_error(e.what());
        throw_java(env, e.what());
    } catch (...) {
        set_error("notifyWorldState failed");
        throw_java(env, "notifyWorldState failed");
    }
}

// Not under g_mutex: the render thread may hold it, in a frame the loss has
// stopped, and this runs where Minecraft is about to end the game.
extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_reportHostDeviceLoss(
    JNIEnv* env,
    jclass,
    jstring message) {
    try {
        report_host_device_loss(jstring_to_string(env, message));
    } catch (...) {
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_invalidateRenderFrame(
    JNIEnv* env,
    jclass,
    jstring reason) {
    try {
        std::scoped_lock lock(g_mutex);
        invalidate_render_frame_submission(jstring_to_string(env, reason));
    } catch (...) {
    }
}

void update_present_camera(
    jdouble x,
    jdouble y,
    jdouble z,
    const float view_matrix[16],
    jfloat fov_degrees,
    jfloat aspect_ratio,
    jlong frame_id,
    std::string source,
    bool render_frame_source) {
    const uint64_t next_frame_id = static_cast<uint64_t>(std::max<jlong>(0, frame_id));
    g_present_camera_available = true;
    g_present_camera_frame_id = next_frame_id;
    g_present_camera_x = static_cast<float>(x);
    g_present_camera_y = static_cast<float>(y);
    g_present_camera_z = static_cast<float>(z);
    g_present_camera_axes = renderer::scene::camera_axes_from_view(view_matrix);
    g_present_camera_fov_degrees = std::clamp(static_cast<float>(fov_degrees), 1.0f, 170.0f);
    g_present_camera_aspect_ratio = std::max(static_cast<float>(aspect_ratio), 0.01f);
    g_present_camera_source = std::move(source);
    if (render_frame_source) {
        g_render_frame_camera_available = true;
        g_render_frame_camera_frame_id = next_frame_id;
    }
}

// Terrain seam (GOAL.md G1 item 10): CHUNK_COLUMN, CHUNK_COLUMN_REMOVE,
// BIOME_COLORS, BLOCK_STATE_REGISTRY and SOURCE_MANIFEST. The client thread
// only validates the header and copies the bytes; section admission lane
// workers decode, apply and mesh them in arrival order. Bad content is
// omitted and counted in SECTIONS_FAILED; only a null or non-direct buffer
// throws.
extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_submitTerrainPacket(
    JNIEnv* env,
    jclass,
    jobject packet_buffer) {
    const auto received_at = std::chrono::steady_clock::now();
    void* data = packet_buffer == nullptr ? nullptr : env->GetDirectBufferAddress(packet_buffer);
    if (data == nullptr) {
        jclass illegal_argument = env->FindClass("java/lang/IllegalArgumentException");
        if (illegal_argument != nullptr) {
            env->ThrowNew(illegal_argument, packet_buffer == nullptr
                ? "terrain packet buffer is null"
                : "terrain packet buffer must be direct");
        }
        return;
    }
    try {
        const jlong capacity = env->GetDirectBufferCapacity(packet_buffer);
        const auto bytes = static_cast<std::size_t>(std::max<jlong>(0, capacity));
        const auto* raw = static_cast<const std::uint8_t*>(data);
        const std::uint64_t world_generation = g_world_session_generation.load();
        const renderer::seam::PacketValidationResult validation =
            renderer::seam::validate_packet(
                raw,
                bytes,
                world_generation,
                g_active_resource_generation.load(std::memory_order_relaxed));
        std::uint32_t section_count = 0;
        R2PacketHeader header{};
        if (bytes >= sizeof(R2PacketHeader)) {
            header = renderer::seam::packet_copy_from<R2PacketHeader>(raw);
            if (header.packetType == R2_PKT_CHUNK_COLUMN
                && bytes >= sizeof(R2PacketHeader) + sizeof(R2ChunkColumn)) {
                section_count = renderer::seam::packet_copy_from<R2ChunkColumn>(
                    raw + sizeof(R2PacketHeader)).sectionCount;
            }
        }
        if (!validation.ok) {
            // A packet from the world native just left is stale, not bad.
            if (validation.reason != R2_REJECT_STALE_WORLD_GENERATION) {
                g_section_palette_admission_lane.note_failed_sections(
                    std::max<std::uint32_t>(1, section_count));
            }
            return;
        }
        switch (header.packetType) {
        case R2_PKT_CHUNK_COLUMN:
        case R2_PKT_CHUNK_COLUMN_REMOVE:
        case R2_PKT_BIOME_COLORS:
        case R2_PKT_BLOCK_STATE_REGISTRY:
        case R2_PKT_SOURCE_MANIFEST:
            break;
        default:
            g_section_palette_admission_lane.note_failed_sections(1);
            return;
        }
        renderer::scene_async::TerrainPacket packet{};
        packet.bytes = g_section_palette_admission_lane.take_packet_bytes();
        packet.bytes.assign(raw, raw + bytes);
        packet.world_generation = header.worldGeneration != 0 ? header.worldGeneration : world_generation;
        packet.received_at = received_at;
        packet.section_count = section_count;
        g_sections_received.fetch_add(section_count, std::memory_order_relaxed);
        g_section_palette_admission_lane.submit_terrain_packet(std::move(packet));
    } catch (...) {
        g_section_palette_admission_lane.note_failed_sections(1);
    }
}

// ENTITY_FRAME, once per rendered frame on the render thread, before
// beginFrame: the first `used_bytes` bytes of the direct buffer. Takes no
// renderer lock, allocates nothing and never throws;
// returns R2_REJECT_NONE or the reason the packet was refused, which the
// status counters count.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_submitEntityFramePacket(
    JNIEnv* env,
    jclass,
    jobject packet_buffer,
    jint used_bytes) {
    void* const data = packet_buffer == nullptr ? nullptr : env->GetDirectBufferAddress(packet_buffer);
    const jlong capacity = data == nullptr ? 0 : env->GetDirectBufferCapacity(packet_buffer);
    if (capacity <= 0 || used_bytes <= 0 || static_cast<jlong>(used_bytes) > capacity) {
        return renderer::frame::submit_world_rt_entity_frame(
            nullptr, 0, 0, 0);
    }
    return renderer::frame::submit_world_rt_entity_frame(
        data,
        static_cast<std::size_t>(used_bytes),
        g_world_session_generation.load(std::memory_order_acquire),
        g_active_resource_generation.load(std::memory_order_acquire));
}

// PARTICLE_FRAME, as ENTITY_FRAME.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_submitParticleFramePacket(
    JNIEnv* env,
    jclass,
    jobject packet_buffer,
    jint used_bytes) {
    void* const data = packet_buffer == nullptr ? nullptr : env->GetDirectBufferAddress(packet_buffer);
    const jlong capacity = data == nullptr ? 0 : env->GetDirectBufferCapacity(packet_buffer);
    if (capacity <= 0 || used_bytes <= 0 || static_cast<jlong>(used_bytes) > capacity) {
        return renderer::frame::submit_world_rt_particle_frame(nullptr, 0, 0, 0);
    }
    return renderer::frame::submit_world_rt_particle_frame(
        data,
        static_cast<std::size_t>(used_bytes),
        g_world_session_generation.load(std::memory_order_acquire),
        g_active_resource_generation.load(std::memory_order_acquire));
}

// WEATHER_FRAME, stamped with its camera's frame id as ENTITY_FRAME is.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_submitWeatherFramePacket(
    JNIEnv* env,
    jclass,
    jobject packet_buffer,
    jint used_bytes) {
    void* const data = packet_buffer == nullptr ? nullptr : env->GetDirectBufferAddress(packet_buffer);
    const jlong capacity = data == nullptr ? 0 : env->GetDirectBufferCapacity(packet_buffer);
    if (capacity <= 0 || used_bytes <= 0 || static_cast<jlong>(used_bytes) > capacity) {
        return renderer::frame::submit_world_rt_weather_frame(nullptr, 0, 0);
    }
    return renderer::frame::submit_world_rt_weather_frame(
        data,
        static_cast<std::size_t>(used_bytes),
        g_world_session_generation.load(std::memory_order_acquire));
}

// The black-body group a block's light is given off in, for its debris
// (material/black_body_emitters.h); 0 for none. Never throws.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_blockEmitterGroup(
    JNIEnv* env,
    jclass,
    jstring block_id) {
    if (block_id == nullptr) {
        return 0;
    }
    const char* const chars = env->GetStringUTFChars(block_id, nullptr);
    if (chars == nullptr) {
        return 0;
    }
    jint group = 0;
    try {
        group = renderer::material::block_emitter_group(chars);
    } catch (...) {
        group = 0;
    }
    env->ReleaseStringUTFChars(block_id, chars);
    return group;
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_submitFrameSnapshot(
    JNIEnv* env,
    jclass,
    jobject packet_buffer) {
    std::scoped_lock lock(g_mutex);
    try {
        if (packet_buffer == nullptr) {
            throw std::runtime_error("frame snapshot packet buffer is null");
        }
        void* data = env->GetDirectBufferAddress(packet_buffer);
        const jlong capacity = env->GetDirectBufferCapacity(packet_buffer);
        if (data == nullptr || capacity <= 0) {
            throw std::runtime_error("frame snapshot packet buffer must be direct");
        }
        const renderer::seam::PacketValidationResult validation =
            renderer::seam::validate_packet(
                data,
                static_cast<std::size_t>(capacity),
                g_world_session_generation.load(),
                g_active_resource_generation.load(std::memory_order_relaxed));
        if (!validation.ok) {
            std::ostringstream message;
            message << "frame snapshot packet rejected: " << validation.reason_name;
            if (validation.detail != nullptr && validation.detail[0] != '\0') {
                message << ": " << validation.detail;
            }
            throw std::runtime_error(message.str());
        }
        const auto* raw = static_cast<const std::uint8_t*>(data);
        const R2PacketHeader header = renderer::seam::packet_copy_from<R2PacketHeader>(raw);
        if (header.packetType != R2_PKT_FRAME_SNAPSHOT) {
            throw std::runtime_error("frame snapshot submit received non-frame packet type");
        }
        const FrameSnapshotDispatchResult dispatch = dispatch_frame_snapshot_packet(raw, header);
        if (!dispatch.admitted) {
            std::ostringstream message;
            message << "frame snapshot not admitted";
            if (!dispatch.detail.empty()) {
                message << ": " << dispatch.detail;
            }
            throw std::runtime_error(message.str());
        }
    } catch (const std::exception& e) {
        set_error(e.what());
        jclass illegal_state = env->FindClass("java/lang/IllegalStateException");
        if (illegal_state != nullptr) {
            env->ThrowNew(illegal_state, e.what());
        }
        return;
    } catch (...) {
        set_error("submitFrameSnapshot failed");
        jclass illegal_state = env->FindClass("java/lang/IllegalStateException");
        if (illegal_state != nullptr) {
            env->ThrowNew(illegal_state, "submitFrameSnapshot failed");
        }
        return;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_submitMinecraftFrameFacts(
    JNIEnv* env,
    jclass,
    jobject packet_buffer) {
    std::scoped_lock lock(g_mutex);
    try {
        if (packet_buffer == nullptr) {
            throw std::runtime_error("Minecraft frame facts packet buffer is null");
        }
        void* data = env->GetDirectBufferAddress(packet_buffer);
        const jlong capacity = env->GetDirectBufferCapacity(packet_buffer);
        if (data == nullptr || capacity <= 0) {
            throw std::runtime_error("Minecraft frame facts packet buffer must be direct");
        }
        const renderer::seam::PacketValidationResult validation =
            renderer::seam::validate_packet(
                data,
                static_cast<std::size_t>(capacity),
                g_world_session_generation.load(),
                g_active_resource_generation.load(std::memory_order_relaxed));
        if (!validation.ok) {
            std::ostringstream message;
            message << "Minecraft frame facts packet rejected: " << validation.reason_name;
            if (validation.detail != nullptr && validation.detail[0] != '\0') {
                message << ": " << validation.detail;
            }
            throw std::runtime_error(message.str());
        }
        const auto* raw = static_cast<const std::uint8_t*>(data);
        const R2PacketHeader header = renderer::seam::packet_copy_from<R2PacketHeader>(raw);
        if (header.packetType != R2_PKT_MINECRAFT_FRAME_FACTS) {
            throw std::runtime_error("Minecraft frame facts submit received non-frame-facts packet type");
        }
        const MinecraftFrameFactsDispatchResult dispatch = dispatch_minecraft_frame_facts_packet(raw, header);
        if (!dispatch.admitted) {
            std::ostringstream message;
            message << "Minecraft frame facts not admitted";
            if (!dispatch.detail.empty()) {
                message << ": " << dispatch.detail;
            }
            throw std::runtime_error(message.str());
        }
    } catch (const std::exception& e) {
        set_error(e.what());
        jclass illegal_state = env->FindClass("java/lang/IllegalStateException");
        if (illegal_state != nullptr) {
            env->ThrowNew(illegal_state, e.what());
        }
        return;
    } catch (...) {
        set_error("submitMinecraftFrameFacts failed");
        jclass illegal_state = env->FindClass("java/lang/IllegalStateException");
        if (illegal_state != nullptr) {
            env->ThrowNew(illegal_state, "submitMinecraftFrameFacts failed");
        }
        return;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_beginFrame(JNIEnv*, jclass) {
    const auto begin_frame_lock_requested = std::chrono::steady_clock::now();
    std::scoped_lock lock(g_mutex);
    const auto begin_frame_started = std::chrono::steady_clock::now();
    static std::chrono::steady_clock::time_point last_begin_frame{};
    const bool begin_frame_follows = last_begin_frame != std::chrono::steady_clock::time_point{};
    const auto begin_frame_period = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(begin_frame_lock_requested - last_begin_frame).count());
    const std::uint64_t begin_frame_period_native = g_cpu_native_since_begin;
    last_begin_frame = begin_frame_lock_requested;
    g_cpu_native_since_begin = 0;
    // A frame RTXPT recorded that the last present did not submit counts for
    // nothing, whatever this frame submits.
    g_rtxpt_frame.abort();
    const std::uint64_t begin_frame_lock_wait = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            begin_frame_started - begin_frame_lock_requested).count());
    BeginFrameMarks marks{};
    marks.last = begin_frame_started;
    WorldRtNativeBeginFrameMicros begin_frame_times{};
    bool begin_frame_perf_recorded = false;
    const auto note_begin_frame_perf = [&] {
        if (begin_frame_perf_recorded) {
            return;
        }
        begin_frame_times.total = elapsed_micros(begin_frame_started);
        g_cpu_native_since_begin += begin_frame_lock_wait + begin_frame_times.total;
        marks.mark("tail");
        if (begin_frame_times.total < k_world_rt_hitch_threshold_micros) {
            begin_frame_perf_recorded = true;
            return;
        }
        log_world_rt_hitch(
            "native-begin-frame",
            begin_frame_times.total,
            "frame=" + std::to_string(g_frame_index)
                + ":lockWaitUs=" + std::to_string(begin_frame_lock_wait)
                + ":segmentsUs=" + marks.format()
                + ":palettePublishUs=" + std::to_string(begin_frame_times.palette_publish)
                + ":priorityUs=" + std::to_string(begin_frame_times.priority_update)
                + ":proxyPublishUs=" + std::to_string(begin_frame_times.proxy_publish)
                + ":selectionUs="
                    + std::to_string(begin_frame_times.selected_hit_data_prepare)
                + ":lightingPrepareUs=" + std::to_string(begin_frame_times.lighting_prepare)
                + ":tlasPrepareUs=" + std::to_string(begin_frame_times.tlas_prepare)
                + ":pipelinePrepareUs=" + std::to_string(begin_frame_times.pipeline_prepare)
                + ":frameResourcesPrepareUs="
                    + std::to_string(begin_frame_times.frame_resources_prepare)
                + ":constantsPrepareUs=" + std::to_string(begin_frame_times.constants_prepare)
                + ":readyUs=" + std::to_string(begin_frame_times.readiness)
                + ":acquireUs=" + std::to_string(begin_frame_times.acquire)
                + ":recordUs=" + std::to_string(begin_frame_times.record));
        begin_frame_perf_recorded = true;
    };
    // A world frame that fails before WorldFrameBegin counts as it would.
    bool world_frame_counted = false;
    const auto count_failed_world_frame = [&] {
        if (!world_frame_counted && g_frame_content_mode == "WORLD") {
            g_world_frames.begun.fetch_add(1, std::memory_order_relaxed);
            note_world_frame_skipped("begin-frame-failed");
        }
    };
    try {
        consume_chunk_publication_worker_failure();
        require_native_device_not_blocked("beginFrame");
        if (!g_initialized || !g_present_available) {
            note_begin_frame_perf();
            return k_frame_disposition_fatal;
        }
        apply_pending_source_manifest();
        refresh_gpu_memory_budget_if_due();
        log_terrain_pipeline_if_due();
        note_day_time_jump();
        note_camera_jump();

        marks.mark("enter");
        // Before this frame acquires a committed generation (see the function).
        hand_retired_gpu_owners_to_retire_thread();
        // The Prague dataset, once the loader has put it in GPU memory; it is
        // never replaced, so nothing retires until teardown. take() is one
        // atomic exchange: while the dataset loads or is missing, the frame
        // goes on without it and never waits for the loader.
        if (g_prague_sky == nullptr) {
            g_prague_sky = g_prague_sky_loader.take();
        }
        marks.mark("proxyCommitHandoff");
        if (g_frame_content_mode != "WORLD") {
            // Minecraft draws every non-world screen itself.
            note_begin_frame_perf();
            return k_frame_disposition_world_pending;
        }
        WorldFrameBegin world_frame;
        world_frame_counted = true;
        if (begin_frame_follows) {
            // Taken once a second by a recorded frame; none for a while
            // starts the samples over.
            if (g_cpu_frames.period.size() >= 4096) {
                g_cpu_frames = {};
            }
            g_cpu_frames.period.push_back(begin_frame_period);
            g_cpu_frames.java.push_back(
                begin_frame_period > begin_frame_period_native ? begin_frame_period - begin_frame_period_native : 0);
        }
        if (!g_rt_feature_ready) {
            throw std::runtime_error("world-rt-features-not-ready");
        }
        marks.mark("rtCheck");
        begin_frame_times.palette_publish = 0;
        auto phase_started = std::chrono::steady_clock::now();
        publish_priority_camera();
        begin_frame_times.priority_update = elapsed_micros(phase_started);
        begin_frame_times.proxy_publish = 0;
        marks.mark("priority");
        cleanup_pending_one_time_command_submissions(false);
        marks.mark("residencyMaintenance");
        if (!world_frame_camera_and_world_present()) {
            g_present_trace_last_error = "world-frame-camera-or-world-missing";
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            set_world_rt_failure("world-frame-prerequisites", g_present_trace_last_error);
            note_begin_frame_perf();
            return k_frame_disposition_world_pending;
        }
        // The selection takes the publications since the last frame.
        phase_started = std::chrono::steady_clock::now();
        AppliedSceneChanges applied_scene_changes = apply_published_scene_changes();
        const std::shared_ptr<const renderer::scene::CommittedSceneGeneration>
            frame_scene_generation = g_frame_scene_generation;
        marks.mark("sceneAcquire");
        begin_frame_times.readiness = elapsed_micros(phase_started);
        applied_scene_changes.micros = begin_frame_times.readiness;
        if (!frame_scene_generation || frame_scene_generation->scene_generation == 0
            || frame_scene_generation->world_generation != g_world_session_generation.load()) {
            g_present_trace_last_error = "world-rt-awaiting-publication";
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            set_world_rt_failure("world-rt-selection", g_present_trace_last_error);
            note_begin_frame_perf();
            return k_frame_disposition_world_pending;
        }
        if (skip_world_frame_if_present_slot_busy()) {
            ++g_cpu_frames.busy;
            note_begin_frame_perf();
            return k_frame_disposition_gpu_backpressure;
        }
        if (g_world_rt_tlas_slots.size() != g_frame_submit_context.frame_slots.size()
            || g_world_rt_lights_pass.slots.size() != g_frame_submit_context.frame_slots.size()
            || g_world_rt_exposure.slots.size() != g_frame_submit_context.frame_slots.size()
            || g_world_rt_present_pass.sets.size() != g_frame_submit_context.frame_slots.size()) {
            throw std::runtime_error("world-rt-submit-ring-mismatch");
        }
        const std::uint32_t frame_submit_slot_index =
            g_frame_submit_context.active_frame_slot_index;
        // Pre-acquire may inspect these slot caches, but GPU mutation/replacement
        // starts only after acquire proves this exact submit-slot fence idle.
        renderer::frame::WorldRtTlas& frame_tlas = g_world_rt_tlas_slots.at(frame_submit_slot_index);

        const renderer::scene::SceneFrameRootBuildResult frame_scene_root_build =
            renderer::scene::build_scene_frame_root(
                renderer::scene::SceneFrameRootBuildInput{
                    frame_scene_generation,
                    g_minecraft_frame_pose_facts.dimension_hash(),
                    g_active_resource_generation.load(std::memory_order_acquire)});
        if (!frame_scene_root_build.ready()) {
            g_present_trace_last_error = frame_scene_root_build.blocker;
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            set_world_rt_failure("scene-frame-root", frame_scene_root_build.blocker);
            note_begin_frame_perf();
            return k_frame_disposition_world_pending;
        }
        marks.mark("sceneRoot");
        // One selection drives the TLAS, the section table and lighting, so
        // they always agree. It follows the published changes; nothing here
        // walks every resident section.
        phase_started = std::chrono::steady_clock::now();
        renderer::frame::WorldRtSceneSelection& frame_selection = g_world_rt_scene_selection;
        // The entities of this frame's camera, with the textures already on
        // the GPU or uploaded by this frame.
        // Each prepare its own segment of a hitch line: one of the three held
        // the frame 70-109 ms in the owner's 11-06 run while a mesher worker
        // stalled as long, and the line could not say which.
        const renderer::frame::WorldRtEntityFrame& frame_entities =
            renderer::frame::prepare_world_rt_entities(
                g_present_camera_frame_id,
                g_world_session_generation.load(),
                g_active_resource_generation.load(std::memory_order_acquire));
        marks.mark("entities");
        const renderer::frame::WorldRtParticleFrame& frame_particles =
            renderer::frame::prepare_world_rt_particles(
                g_present_camera_frame_id,
                g_world_session_generation.load(),
                g_active_resource_generation.load(std::memory_order_acquire));
        marks.mark("particles");
        {
            const R2MinecraftFrameFacts* const facts = g_minecraft_frame_pose_facts.facts();
            renderer::frame::WorldRtWeatherInput weather{};
            weather.camera_frame_id = g_present_camera_frame_id;
            weather.camera_x = g_present_camera_x;
            weather.camera_y = g_present_camera_y;
            weather.camera_z = g_present_camera_z;
            weather.world_generation = g_world_session_generation.load();
            // This simulation advances on prepare, including attempts that
            // later skip. Motion since the last submission accumulates in
            // world_rt_weather until commit. Never consume a present delta twice.
            const double now = monotonic_seconds();
            weather.delta_seconds = g_weather_sample_seconds > 0.0 ? now - g_weather_sample_seconds : 0.0;
            g_weather_sample_seconds = now;
            weather.visibility_km = g_renderer_settings.sky.visibility_km;
            if (facts != nullptr) {
                weather.dimension_id_hash = facts->dimensionIdHash;
                // Spectra's volumetric overlay renders physical rain/snow and
                // world_rt_lightning renders bolts; feed real rain and thunder
                // levels so volumetric storm clouds (nimbostratus + towering
                // cumulonimbus) and precipitation match Minecraft's weather.
                weather.rain_level = facts->rainLevel;
                weather.thunder_level = facts->thunderLevel;
                weather.surface_rain_level = facts->rainLevel;
                weather.surface_thunder_level = facts->thunderLevel;
                weather.day_ticks = static_cast<double>(
                    (facts->providedFactsMask & R2_MC_FRAME_FACT_DAY_TIME) != 0 ? facts->dayTime : facts->gameTime)
                    + (std::isfinite(facts->partialTick) ? std::clamp(facts->partialTick, 0.0f, 1.0f) : 0.0f);
                if ((facts->providedFactsMask & R2_MC_FRAME_FACT_CAMERA_SKY_LIGHT) != 0) {
                    weather.camera_sky_light = static_cast<int>(facts->cameraSkyLight);
                }
            }
            renderer::frame::prepare_world_rt_weather(weather, g_renderer_settings.visuals);
            // A precipitation map made again takes the terrain's tiles anew.
            if (const renderer::frame::WorldRtPrecipitationReplay replay =
                    renderer::frame::take_world_rt_precipitation_replay();
                replay.dimension != 0) {
                g_section_palette_admission_lane.request_precipitation_replay(replay.dimension, replay.epoch);
            }
        }
        applied_scene_changes.micros += elapsed_micros(phase_started);
        begin_frame_times.selected_hit_data_prepare = applied_scene_changes.micros;
        // Invisible blocks and terminal omissions settle without a BLAS.
        // A known empty column alone is insufficient while its neighbours build.
        if (frame_selection.instance_count() == 0
            && !g_terrain_store.view_without_surface(frame_scene_generation->world_generation,
                frame_scene_generation->resource_generation,
                g_minecraft_frame_pose_facts.dimension_hash(),
                camera_section_coordinate(g_present_camera_x), camera_section_coordinate(g_present_camera_z))) {
            g_present_trace_last_error = "world-rt-awaiting-terrain";
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            set_world_rt_failure("world-rt-selection", g_present_trace_last_error);
            note_begin_frame_perf();
            return k_frame_disposition_world_pending;
        }
        marks.mark("selection");
        // The build timelines' values for this selection, once: the frame's
        // bake and the frame wait on them (g_frame_build_waits). A failed
        // query skips the frame, which is not submitted without that order.
        if (const VkResult queried = query_completed_build_waits(g_frame_build_waits); queried != VK_SUCCESS) {
            g_present_trace_last_error = "build-timeline-query-failed";
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            note_begin_frame_perf();
            if (queried == VK_ERROR_DEVICE_LOST) {
                mark_native_device_blocked("vkGetSemaphoreCounterValue build timeline failed VkResult="
                    + std::to_string(static_cast<int>(queried)));
                return k_frame_disposition_fatal;
            }
            set_world_rt_failure("build-timelines", g_present_trace_last_error);
            return k_frame_disposition_gpu_backpressure;
        }
        phase_started = std::chrono::steady_clock::now();
        if (rtxpt_precompiling()) {
            // RTXPT's pipelines are still compiling (start_rtxpt_precompile):
            // frames are skipped until they are done, not stalled.
            g_present_trace_last_error = "rtxpt-compiling";
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            set_world_rt_failure("rtxpt", g_present_trace_last_error);
            note_begin_frame_perf();
            return k_frame_disposition_world_pending;
        }
        follow_path_tracer_setting();
        if (!g_rtxpt_trace) {
            // RTXPT could not be made (RTXPT_FRAME state=absent in the
            // log); nothing else traces the world, so the host is told no
            // frame will come, and Minecraft draws the world itself.
            g_present_trace_last_error = "rtxpt-unavailable";
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            set_world_rt_failure("rtxpt", g_present_trace_last_error);
            note_begin_frame_perf();
            return k_frame_disposition_fatal;
        }
        rebuild_world_rt_pipelines_to_features();
        const renderer::frame::WorldRtPipelineFrameResult pre_acquired_pipeline_frame =
            renderer::frame::acquire_world_rt_pipeline_cache(g_world_rt_pipeline_cache);
        begin_frame_times.pipeline_prepare = elapsed_micros(phase_started);
        const renderer::frame::WorldRtFrameResourceShape frame_resource_shape =
            present_trace_resource_shape();
        phase_started = std::chrono::steady_clock::now();
        renderer::frame::WorldRtPreparedFrameConstantsFrame pre_resolved_frame_constants =
            prepare_present_trace_frame_constants(
                frame_selection,
                frame_entities,
                frame_particles,
                frame_resource_shape.width,
                frame_resource_shape.height);
        begin_frame_times.constants_prepare = elapsed_micros(phase_started);
        marks.mark("pipelineConstants");
        // The selection follows this frame's committed generation: its TLAS
        // instances are recorded as they are. A BLAS a worker retires from now
        // on reaches the frame-retire queue only at a later beginFrame, keyed
        // on this frame's retire value or a newer one.
        phase_started = std::chrono::steady_clock::now();
        if (g_world_rt_frame_resource_prewarm_deferred
            || frame_resource_shape != g_world_rt_frame_resource_prewarm_shape) {
            prewarm_world_rt_frame_resource_pool_for_current_swapchain();
        }
        require_native_device_not_blocked("beginFrame before frame resource acquire");
        PreparedPresentTraceFrameResources pre_acquired_frame_resources =
            acquire_present_trace_frame_resources(frame_resource_shape);
        begin_frame_times.frame_resources_prepare = elapsed_micros(phase_started);
        if (!pre_acquired_frame_resources.acquired) {
            const std::string reason = pre_acquired_frame_resources.skip_reason.empty()
                ? "world-rt-frame-resources-unavailable"
                : pre_acquired_frame_resources.skip_reason;
            g_present_trace_last_error = reason;
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            ++g_cpu_frames.busy;
            note_begin_frame_perf();
            return k_frame_disposition_gpu_backpressure;
        }

        marks.mark("frameResources");
        bool acquired_frame = false;
        bool frame_submit_slot_idle_proven = false;
        bool command_buffer_open = false;
        VkCommandBuffer acquired_command_buffer = VK_NULL_HANDLE;
        bool record_started = false;
        std::chrono::steady_clock::time_point record_start_time{};
        try {
            require_native_device_not_blocked("beginFrame before frame acquire");
            if (pre_resolved_frame_constants.ready) {
                phase_started = std::chrono::steady_clock::now();
                upload_host_visible(
                    pre_acquired_frame_resources.lease.resources().camera_history,
                    &pre_resolved_frame_constants.frame.prepared.camera_history,
                    sizeof(pre_resolved_frame_constants.frame.prepared.camera_history));
                pre_resolved_frame_constants.camera_history_uploaded = true;
                begin_frame_times.constants_prepare += elapsed_micros(phase_started);
            }
            phase_started = std::chrono::steady_clock::now();
            const renderer::present::PresentFrameBeginResult frame =
                renderer::present::begin_present_frame_after_idle(present_frame_begin_info());
            begin_frame_times.acquire = elapsed_micros(phase_started);
            if (frame.skipped) {
                g_present_trace_last_error =
                    frame.skip_reason == nullptr ? "present-frame-skipped" : frame.skip_reason;
                return_present_trace_frame_resources(pre_acquired_frame_resources);
                note_begin_frame_perf();
                return k_frame_disposition_wsi_transient;
            }
            acquired_frame = true;
            acquired_command_buffer = frame.command_buffer;
            if (renderer::present::present_frame_recorded(g_frame_submit_context)) {
                throw std::runtime_error("world-rt-frame-recorded-before-world-record");
            }
            if (g_frame_submit_context.active_frame_slot_index != frame_submit_slot_index) {
                throw std::runtime_error("world-rt-submit-slot-changed-during-acquire");
            }
            const renderer::present::FrameSubmitSlot& acquired_frame_slot =
                renderer::present::active_frame_submit_slot(g_frame_submit_context);
            if (acquired_frame_slot.image_index != frame.image_index) {
                throw std::runtime_error("world-rt-acquired-image-submit-slot-mismatch");
            }
            frame_submit_slot_idle_proven = true;
            require_native_device_not_blocked("beginFrame after frame acquire");
            phase_started = std::chrono::steady_clock::now();
            begin_world_rt_command_buffer(acquired_command_buffer);
            command_buffer_open = true;
            marks.mark("acquireBegin");
            record_start_time = std::chrono::steady_clock::now();
            record_started = true;
            require_native_device_not_blocked("beginFrame before WORLD record");
            if (!record_world_rt_frame(
                acquired_command_buffer,
                frame.image_index,
                frame_tlas,
                frame_submit_slot_index,
                *frame_scene_root_build.root,
                frame_selection,
                frame_entities,
                frame_particles,
                applied_scene_changes,
                command_buffer_open,
                pre_acquired_pipeline_frame,
                pre_acquired_frame_resources,
                pre_resolved_frame_constants)) {
                vkResetCommandBuffer(acquired_command_buffer, 0);
                command_buffer_open = false;
                if (frame_submit_slot_index < g_world_rt_tlas_slots.size()) {
                    renderer::frame::abort_world_rt_tlas(g_world_rt_tlas_slots[frame_submit_slot_index]);
                }
                renderer::frame::abort_world_rt_entities(frame_submit_slot_index);
                renderer::frame::abort_world_rt_particles(frame_submit_slot_index);
                renderer::frame::abort_world_rt_clouds(g_world_rt_clouds);
                renderer::frame::abort_world_rt_sky_tables(g_world_rt_sky_tables);
                note_begin_frame_perf();
                return k_frame_disposition_wsi_transient;
            }
            command_buffer_open = false;
            require_native_device_not_blocked("beginFrame after WORLD record");
            begin_frame_times.record = elapsed_micros(record_start_time);
            marks.mark("record");
            renderer::present::mark_present_frame_recorded(g_frame_submit_context);
            // Every trace-ready section of the generation is an instance.
            world_frame.recorded(*frame_scene_generation, true);
            note_begin_frame_perf();
            g_cpu_frames.native.push_back(begin_frame_times.total);
            return k_frame_disposition_recorded;
        } catch (const renderer::device::VulkanDeviceLostError&) {
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            throw;
        } catch (...) {
            const std::exception_ptr record_failure = std::current_exception();
            if (record_started && begin_frame_times.record == 0) {
                begin_frame_times.record = elapsed_micros(record_start_time);
            }
            renderer::present::clear_present_frame_recorded(g_frame_submit_context);
            if (acquired_frame && acquired_command_buffer != VK_NULL_HANDLE) {
                const VkResult reset = vkResetCommandBuffer(acquired_command_buffer, 0);
                command_buffer_open = false;
                if (reset != VK_SUCCESS) {
                    mark_native_device_blocked(
                        "vkResetCommandBuffer WORLD record failure left recorded owners active VkResult="
                        + std::to_string(static_cast<int>(reset)));
                    check(reset, "vkResetCommandBuffer WORLD record failure");
                }
            }
            if (acquired_frame && frame_submit_slot_idle_proven) {
                release_and_abort_world_frame_after_command_reset(
                    frame_submit_slot_index);
            }
            return_present_trace_frame_resources(pre_acquired_frame_resources);
            std::rethrow_exception(record_failure);
        }
    } catch (const renderer::device::VulkanDeviceLostError& e) {
        note_begin_frame_perf();
        count_failed_world_frame();
        mark_native_device_blocked(e.what());
        return k_frame_disposition_fatal;
    } catch (const std::exception& e) {
        // The record failure above returned what the frame had acquired.
        note_begin_frame_perf();
        count_failed_world_frame();
        return frame_failed(e.what());
    } catch (...) {
        note_begin_frame_perf();
        count_failed_world_frame();
        return frame_failed("beginFrame failed");
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_present(JNIEnv*, jclass) {
    std::scoped_lock lock(g_mutex);
    const auto present_started = std::chrono::steady_clock::now();
    WorldRtNativePresentMicros present_times{};
    bool present_perf_recorded = false;
    const auto note_present_perf = [&] {
        if (present_perf_recorded) {
            return;
        }
        present_times.total = elapsed_micros(present_started);
        g_cpu_frames.present.push_back(present_times.total);
        g_cpu_native_since_begin += present_times.total;
        log_world_rt_hitch(
            "native-present",
            present_times.total,
            "frame=" + std::to_string(g_frame_index)
                + ":submitUs=" + std::to_string(present_times.submit));
        present_perf_recorded = true;
    };
    WorldFramePresent world_frame;
    try {
        consume_chunk_publication_worker_failure();
        require_native_device_not_blocked("present");
        if (!g_initialized || !g_present_available
            || !renderer::present::present_frame_recorded(g_frame_submit_context)) {
            g_present_trace_prepared_resource_token = {};
            renderer::frame::reset_world_rt_temporal_frame_state(g_pending_world_rt_temporal_frame_state);
            g_pending_world_rt_temporal_frame_state_valid = false;
                note_present_perf();
            return frame_failed("present-frame-not-recorded");
        }
        if (!g_frame_submit_context.prepared_frame.valid) {
            throw std::runtime_error("present-frame-submit-slot-missing");
        }
        const std::uint32_t submitted_frame_slot_index =
            g_frame_submit_context.prepared_frame.slot_index;
        // Whatever beginFrame recorded is submitted: anything it references
        // that is retired meanwhile is keyed on this frame's retire value or
        // a newer one, so a newer publication cannot invalidate it.
        const renderer::frame::WorldRtFrameResourceToken prepared_resource_token =
            g_present_trace_prepared_resource_token;
        renderer::frame::WorldRtTlas& submitted_frame_tlas =
            g_world_rt_tlas_slots.at(submitted_frame_slot_index);

        renderer::present::PresentFrameSubmitResult submit_result{};
        {
            require_native_device_not_blocked("present before queue submit");
            const auto submit_started = std::chrono::steady_clock::now();
            submit_result = renderer::present::submit_present_frame(present_frame_submit_info());
            present_times.submit = elapsed_micros(submit_started);
        }
        if (submit_result.queue_submitted) {
            g_relief_submitted = true;
            world_frame.submitted();
            renderer::frame::note_frame_gpu_timestamps_submitted(
                g_frame_gpu_timestamps,
                submitted_frame_slot_index,
                submit_result.frame_retire_signal_value);
#if RADSER2_GPU_COST
            renderer::diag::gpu_cost_submitted(submit_result.frame_retire_signal_value);
#endif
            using renderer::frame::FrameGpuTimestamp;
            renderer::present::pacer::trace_submitted(
                g_frame_gpu_timestamps.pool,
                renderer::frame::frame_gpu_timestamp_query(submitted_frame_slot_index, FrameGpuTimestamp::WholeBegin),
                renderer::frame::frame_gpu_timestamp_query(submitted_frame_slot_index, FrameGpuTimestamp::WholeEnd),
                g_frame_gpu_timestamps.period_ns,
                g_frame_gpu_timestamps.valid_mask,
                g_frame_submit_context.frame_retire_timeline,
                submit_result.frame_retire_signal_value);
            renderer::frame::note_world_rt_exposure_submitted(g_world_rt_exposure, submitted_frame_slot_index);
            // The eye adapted to this frame's reading.
            if (g_eye_clock_reading_taken) {
                g_eye_clock = g_eye_clock_reading;
                g_eye_clock_reading_taken = false;
            }
        }
        if (!submit_result.queue_submitted) {
            g_present_trace_prepared_resource_token = {};
            renderer::frame::reset_world_rt_temporal_frame_state(g_pending_world_rt_temporal_frame_state);
            g_pending_world_rt_temporal_frame_state_valid = false;
                note_present_perf();
            return frame_failed("present-frame-not-submitted");
        }
        if (submit_result.frame_retire_signal_value == 0) {
            g_present_trace_prepared_resource_token = {};
            renderer::frame::reset_world_rt_temporal_frame_state(g_pending_world_rt_temporal_frame_state);
            g_pending_world_rt_temporal_frame_state_valid = false;
                const std::string reason = "present-frame-retire-signal-missing";
            mark_native_device_blocked(reason);
            throw std::runtime_error(reason);
        }
        // The TLAS build, the entity uploads and RTXPT's frame this frame
        // recorded count from now on.
        renderer::frame::commit_world_rt_tlas(submitted_frame_tlas);
        renderer::frame::commit_world_rt_entities(submitted_frame_slot_index);
        renderer::frame::commit_world_rt_particles(submitted_frame_slot_index);
        renderer::frame::commit_world_rt_weather(submitted_frame_slot_index);
        renderer::frame::commit_world_rt_clouds(g_world_rt_clouds);
        renderer::frame::commit_world_rt_sky_tables(g_world_rt_sky_tables);
        g_rtxpt_frame.commit();
        if (g_reference_begun_frame == g_frame_index) {
            renderer::frame::commit_world_rt_reference(g_world_rt_reference);
        }
        renderer::frame::mark_world_rt_frame_resources_submitted(
            g_present_trace_resource_pool,
            prepared_resource_token,
            submit_result.frame_retire_signal_value);
        if (g_pending_world_rt_temporal_frame_state_valid) {
            g_world_rt_temporal_frame_state = g_pending_world_rt_temporal_frame_state;
            g_previous_present_camera = g_recorded_present_camera;
            renderer::frame::reset_world_rt_temporal_frame_state(
                g_pending_world_rt_temporal_frame_state);
            g_pending_world_rt_temporal_frame_state_valid = false;
        }
        if (!submit_result.submitted) {
            g_present_trace_prepared_resource_token = {};
            throw renderer::device::VulkanDeviceLostError(
                "present-device-lost: device became terminal after frame submit");
        }
        g_present_trace_prepared_resource_token = {};
        ++g_frame_index;
        if (!g_present_logged) {
            g_present_logged = true;
            log_line("PRESENT_OK frameIndex=" + std::to_string(g_frame_index));
        }
        note_present_perf();
        return k_frame_disposition_submitted;
    } catch (const renderer::device::VulkanDeviceLostError& e) {
        note_present_perf();
        mark_native_device_blocked(e.what());
        return k_frame_disposition_fatal;
    } catch (const std::exception& e) {
        // Past this point the frame's GPU work may be in flight with its
        // resources not handed to the retire timeline, so no later frame may
        // reuse them: the device is blocked. A failed queue submit has
        // already blocked it.
        note_present_perf();
        mark_native_device_blocked(std::string("present failed: ") + e.what());
        return k_frame_disposition_fatal;
    } catch (...) {
        note_present_perf();
        mark_native_device_blocked("present failed: unknown error");
        return k_frame_disposition_fatal;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_shutdown(JNIEnv*, jclass) {
    std::scoped_lock lock(g_mutex);
    try {
        log_line("NATIVE_RENDERER_NATIVE_SHUTDOWN");
        destroy_all();
    } catch (const std::exception& error) {
        log_line(std::string("NATIVE_RENDERER_NATIVE_SHUTDOWN_FAILED error=") + error.what());
    } catch (...) {
        log_line("NATIVE_RENDERER_NATIVE_SHUTDOWN_FAILED error=unknown");
    }
    renderer::diag::engine_log_close();
}

// Spectra's metering readout: {the scene's metered EV100, the exposure in use
// as a camera EV100}, or null before a frame has been metered.
extern "C" JNIEXPORT jdoubleArray JNICALL
Java_renderer_client_nativebridge_RendererNative_exposureReadout(JNIEnv* env, jclass) {
    try {
        jdouble values[2]{};
        {
            std::scoped_lock lock(g_mutex);
            if (!g_world_rt_exposure.has_latest) {
                return nullptr;
            }
            const renderer::frame::WorldRtExposureState& state = g_world_rt_exposure.latest;
            // Exposure = key * 2^(3 - EV100) (frame/world_rt_exposure.h).
            values[0] = state.ev100;
            values[1] = 3.0 + std::log2(static_cast<double>(g_renderer_settings.exposure.key)) - state.log2_applied;
        }
        if (!std::isfinite(values[0]) || !std::isfinite(values[1])) {
            return nullptr;
        }
        jdoubleArray result = env->NewDoubleArray(2);
        if (result == nullptr) {
            env->ExceptionClear();
            return nullptr;
        }
        env->SetDoubleArrayRegion(result, 0, 2, values);
        return result;
    } catch (...) {
        return nullptr;
    }
}

// Spectra's emitter swatches: the colour a black-body group glows in
// (material/black_body_emitters.h), linear Rec.709 at unit luminance; null
// for values outside the settings' domains.
extern "C" JNIEXPORT jdoubleArray JNICALL
Java_renderer_client_nativebridge_RendererNative_emitterColour(
    JNIEnv* env, jclass, jdouble kelvin, jdouble purity_nm, jdouble purity) {
    try {
        if (!(kelvin >= 798.0 && kelvin <= 40000.0) || !(purity_nm >= 380.0 && purity_nm <= 780.0)
            || !(purity >= 0.0 && purity <= 1.0)) {
            return nullptr;
        }
        const std::array<double, 3> rgb = renderer::material::black_body_rec709(kelvin, purity_nm, purity);
        jdoubleArray result = env->NewDoubleArray(3);
        if (result == nullptr) {
            env->ExceptionClear();
            return nullptr;
        }
        env->SetDoubleArrayRegion(result, 0, 3, rgb.data());
        return result;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_renderer_client_nativebridge_RendererNative_getStatusJson(JNIEnv* env, jclass) {
    try {
        const auto counters = renderer_counters_snapshot();
        const std::string json = renderer::diag::counters_snapshot_json(counters);
        return env->NewStringUTF(json.c_str());
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_renderer_client_nativebridge_RendererNative_getChunkPipelineStatusJson(JNIEnv* env, jclass) {
    try {
        const auto counters = renderer_counters_snapshot();
        const std::string json = renderer::diag::counters_snapshot_json(counters);
        return env->NewStringUTF(json.c_str());
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setReferenceAccumulation(JNIEnv*, jclass, jboolean enabled) {
    g_reference_requested.store(enabled == JNI_TRUE, std::memory_order_release);
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setExposureHold(JNIEnv*, jclass, jboolean hold) {
    g_exposure_hold_requested.store(hold == JNI_TRUE, std::memory_order_release);
}

extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_referenceFrames(JNIEnv*, jclass) {
    return static_cast<jint>(g_reference_frames.load(std::memory_order_acquire));
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_setBurstAccumulation(JNIEnv*, jclass, jboolean enabled) {
    g_burst_requested.store(enabled == JNI_TRUE, std::memory_order_release);
}


extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_requestReferenceStatistics(JNIEnv*, jclass) {
    g_reference_statistics_request.fetch_add(1, std::memory_order_acq_rel);
}

// blocks, coverage, energy, its reference error, mean |relative|, reference
// noise (mean and p95), reference frames and burst frames for the latest
// request; null until a submitted frame copied them and completed.
extern "C" JNIEXPORT jdoubleArray JNICALL
Java_renderer_client_nativebridge_RendererNative_referenceStatistics(JNIEnv* env, jclass) {
    std::optional<renderer::frame::WorldRtReferenceStatistics> statistics;
    try {
        std::scoped_lock lock(g_mutex);
        statistics = renderer::frame::world_rt_reference_statistics(
            g_world_rt_reference,
            g_reference_statistics_request.load(std::memory_order_acquire),
            completed_frame_retire_timeline_value());
    } catch (...) {
        statistics.reset();
    }
    if (!statistics.has_value()) {
        return nullptr;
    }
    const std::array<jdouble, 9> values{
        static_cast<jdouble>(statistics->blocks),
        statistics->coverage,
        statistics->energy,
        statistics->energy_reference_error,
        statistics->mean_abs_relative,
        statistics->reference_noise,
        statistics->reference_noise_p95,
        static_cast<jdouble>(statistics->reference_frames),
        static_cast<jdouble>(statistics->burst_frames)};
    jdoubleArray result = env->NewDoubleArray(static_cast<jsize>(values.size()));
    if (result != nullptr) {
        env->SetDoubleArrayRegion(result, 0, static_cast<jsize>(values.size()), values.data());
    }
    return result;
}

// The shader swap's variants (Bench's serve step): each directory not
// yet begun gets its first build on a thread of its own. Returns how many
// are still building, -1 before the world's pipeline exists.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_warmShaderVariants(JNIEnv* env, jclass, jobjectArray directories) {
    try {
        std::vector<std::filesystem::path> paths;
        const jsize count = directories == nullptr ? 0 : env->GetArrayLength(directories);
        for (jsize i = 0; i < count; ++i) {
            jstring value = static_cast<jstring>(env->GetObjectArrayElement(directories, i));
            const std::string text = jstring_to_string(env, value);
            env->DeleteLocalRef(value);
            if (!text.empty()) {
                paths.emplace_back(std::u8string(text.begin(), text.end()));
            }
        }
        std::scoped_lock lock(g_mutex);
        if (!renderer::frame::world_rt_pipeline_cache_ready(g_world_rt_pipeline_cache)) {
            return -1;
        }
        jint building = 0;
        for (const std::filesystem::path& path : paths) {
            auto found = std::find_if(g_shader_variant_warms.begin(), g_shader_variant_warms.end(),
                [&](const std::unique_ptr<ShaderVariantWarm>& warm) { return warm->directory == path; });
            if (found == g_shader_variant_warms.end()) {
                renderer::device::GpuRuntimeContext runtime = gpu_runtime_context();
                renderer::frame::WorldRtPipelineBackendContext context = world_rt_pipeline_backend_context(runtime);
                context.gpu_runtime = nullptr;
                context.shader_directory = path;
                const VkPipelineLayout layout = g_world_rt_pipeline_cache.pipeline.pipeline_layout;
                auto warm = std::make_unique<ShaderVariantWarm>();
                warm->directory = path;
                ShaderVariantWarm* const target = warm.get();
                g_shader_variant_warms.reserve(g_shader_variant_warms.size() + 1);
                target->thread = std::thread([target, context, layout] {
                    const auto started = std::chrono::steady_clock::now();
                    std::string outcome = "built";
                    try {
                        renderer::frame::warm_world_rt_ray_tracing_pipeline(context, layout);
                    } catch (const std::exception& error) {
                        outcome = std::string("failed error=") + error.what();
                    } catch (...) {
                        outcome = "failed";
                    }
                    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - started).count();
                    log_line("SHADER_VARIANT " + outcome + " ms=" + std::to_string(millis)
                        + " shaders=" + target->directory.string());
                    target->done.store(true, std::memory_order_release);
                });
                g_shader_variant_warms.push_back(std::move(warm));
                found = std::prev(g_shader_variant_warms.end());
            }
            building += (*found)->done.load(std::memory_order_acquire) ? 0 : 1;
        }
        return building;
    } catch (...) {
        return -1;
    }
}

// The frames from the next one on are traced with the shaders in
// `directory`, "" for the build's (Bench's serve step): 1 once the
// pipeline is built from them, 0 until a frame rebuilds it, -1 where that
// failed.
extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_useShaderVariant(JNIEnv* env, jclass, jstring directory) {
    try {
        const std::string text = jstring_to_string(env, directory);
        const std::filesystem::path path(std::u8string(text.begin(), text.end()));
        std::scoped_lock lock(g_mutex);
        g_shader_directory = path;
        if (g_world_rt_pipeline_cache.shader_directory == path) {
            return 1;
        }
        return g_pipeline_build_failed && g_shader_failed_directory == path ? -1 : 0;
    } catch (...) {
        return -1;
    }
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_drainGpuPassMicros(JNIEnv* env, jclass) {
    std::vector<jlong> values;
    try {
        std::scoped_lock lock(g_mutex);
        if (g_frame_gpu_timestamps.pool != VK_NULL_HANDLE
            && !g_native_device_blocked_for_workers.load(std::memory_order_acquire)) {
            std::uint64_t composited = 0;
            if (g_present_context.host.composite_done != VK_NULL_HANDLE) {
                vkGetSemaphoreCounterValue(g_device_context.device, g_present_context.host.composite_done, &composited);
            }
            renderer::frame::collect_frame_gpu_timestamps(g_frame_gpu_timestamps,
                g_device_context.device, completed_frame_retire_timeline_value(), composited);
        }
        auto& timestamps = g_frame_gpu_timestamps;
        values.reserve((timestamps.completed_count + 4096) * 22);
        for (std::size_t i = 0; i < timestamps.completed_count; ++i) {
            const auto& pass = timestamps.completed[(timestamps.completed_next
                + renderer::frame::k_frame_gpu_pass_capacity - timestamps.completed_count + i)
                % renderer::frame::k_frame_gpu_pass_capacity];
            values.push_back(pass.whole == UINT64_MAX ? -1 : static_cast<jlong>(pass.whole));
            values.push_back(pass.whole == UINT64_MAX ? -1 : static_cast<jlong>(pass.tlas));
            values.push_back(pass.whole == UINT64_MAX ? -1 : static_cast<jlong>(pass.trace));
            values.push_back(pass.whole == UINT64_MAX ? -1 : static_cast<jlong>(pass.reconstruction));
            values.push_back(pass.composite == UINT64_MAX ? -1 : static_cast<jlong>(pass.composite));
            values.push_back(-1);
            values.push_back(static_cast<jlong>(pass.begin_ns));
            values.push_back(static_cast<jlong>(pass.end_ns));
            values.push_back(static_cast<jlong>(pass.serial));
            for (const std::uint64_t micros : {pass.clouds, pass.rtxpt_build, pass.rtxpt_cache, pass.rtxpt_fill,
                     pass.overlay, pass.cloud_map, pass.cloud_shadow, pass.entities, pass.before_trace, pass.output,
                     pass.rtxpt_guides, pass.overlay_clouds, pass.rain_project}) {
                values.push_back(pass.whole == UINT64_MAX ? -1 : static_cast<jlong>(micros));
            }
        }
        timestamps.completed_count = 0;
        std::vector<renderer::present::DxgiPresentDraw> draws(4096);
        const auto count = renderer::present::dxgi_drain_present_draws(draws.data(), draws.size());
        for (std::size_t i = 0; i < count; ++i) {
            values.insert(values.end(),
                {-1, -1, -1, -1, -1, static_cast<jlong>(draws[i].micros), static_cast<jlong>(draws[i].begin_ns),
                    static_cast<jlong>(draws[i].end_ns), 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1});
        }
    } catch (...) {
        values.clear();
    }
    jlongArray result = env->NewLongArray(static_cast<jsize>(values.size()));
    if (result != nullptr && !values.empty()) {
        env->SetLongArrayRegion(result, 0, static_cast<jsize>(values.size()), values.data());
    }
    return result;
}

extern "C" JNIEXPORT jlong JNICALL
Java_renderer_client_nativebridge_RendererNative_frameSerial(JNIEnv*, jclass) {
    return static_cast<jlong>(g_world_frames.begun.load(std::memory_order_relaxed));
}

extern "C" JNIEXPORT jstring JNICALL
Java_renderer_client_nativebridge_RendererNative_skipReasonCounts(JNIEnv* env, jclass) {
    std::string json = "{}";
    try {
        std::scoped_lock lock(g_mutex);
        std::ostringstream out;
        out << '{';
        bool first = true;
        for (const auto& [reason, count] : g_world_frames.skip_reasons) {
            out << (first ? "" : ",") << '"' << escape_json(reason) << "\":" << count;
            first = false;
        }
        out << '}';
        json = out.str();
    } catch (...) {
        json = "{}";
    }
    return env->NewStringUTF(json.c_str());
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_runtimeCounters(JNIEnv* env, jclass) {
    constexpr jsize k_counter_count = 21;
    std::array<jlong, k_counter_count> counters{};
    try {
        std::scoped_lock lock(g_mutex);
        const auto value = [](std::uint64_t count) {
            return static_cast<jlong>(std::min<std::uint64_t>(
                count,
                static_cast<std::uint64_t>(std::numeric_limits<jlong>::max())));
        };
        const renderer::scene_async::SectionPalettePipelineCounts palette =
            g_section_palette_admission_lane.pipeline_counts();
        const renderer::scene_async::SceneResidencyCounts residency =
            g_scene_residency_lane.counts();
        const std::shared_ptr<const renderer::scene::CommittedSceneGeneration> committed =
            g_committed_scene_generation_owner.acquire();
        // VK_EXT_memory_budget over device-local heaps, as of the last
        // once-per-second refresh in beginFrame.
        const renderer::device::DeviceLocalMemoryBudget& budget = g_device_context.memory_budget;
        counters[0] = 1;
        counters[1] = value(g_world_frames.begun.load(std::memory_order_relaxed));
        counters[2] = value(g_world_frames.submitted.load(std::memory_order_relaxed));
        counters[3] = value(g_world_frames.skipped.load(std::memory_order_relaxed));
        counters[4] = budget.valid ? value(budget.device_local_usage_bytes) : 0;
        counters[5] = budget.valid ? value(budget.device_local_budget_bytes) : 0;
        counters[6] = value(g_sections_received.load(std::memory_order_relaxed));
        counters[7] = value(palette.meshed_total_count);
        counters[8] = value(residency.completed_count);
        counters[9] = value(palette.failed_total_count);
        counters[10] = value(palette.queued_count);
        counters[11] = value(palette.worker_count);
        counters[12] = value(palette.ready_surface_count + residency.pending_count);
        counters[13] = value(residency.in_flight_count + residency.ready_count);
        counters[14] = committed != nullptr ? value(committed->ready_slot_count) : 0;
        counters[15] = value(palette.no_surface_count);
        counters[16] = value(g_host_composite_failed_count.load(std::memory_order_relaxed));
        counters[17] = value(palette.unmapped_emitter_state_count);
        counters[18] = value(renderer::scene_async::scene_residency_build_gpu_micros());
        counters[19] = value(renderer::scene_async::scene_residency_upload_gpu_micros());
        counters[20] = value(palette.omitted_block_count);
    } catch (...) {
        counters = {};
    }
    jlongArray result = env->NewLongArray(k_counter_count);
    if (result != nullptr) {
        env->SetLongArrayRegion(result, 0, k_counter_count, counters.data());
    }
    return result;
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_drainSectionVisibleMicros(JNIEnv* env, jclass) {
    std::vector<jlong> values;
    try {
        const std::vector<std::uint64_t> samples = g_section_visible_latency.drain();
        values.reserve(samples.size());
        for (const std::uint64_t sample : samples) {
            values.push_back(static_cast<jlong>(sample));
        }
    } catch (...) {
        values.clear();
    }
    jlongArray result = env->NewLongArray(static_cast<jsize>(values.size()));
    if (result != nullptr && !values.empty()) {
        env->SetLongArrayRegion(result, 0, static_cast<jsize>(values.size()), values.data());
    }
    return result;
}

// Sections whose latest packet a submitted frame first traced since the last
// call: {now, then dimension hash, x, y, z, received for each}, the times in
// nanoseconds of the steady clock, oldest first.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_drainVisibleSections(JNIEnv* env, jclass) {
    std::vector<jlong> values;
    try {
        const auto nanos = [](const std::chrono::steady_clock::time_point when) {
            return static_cast<jlong>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(when.time_since_epoch()).count());
        };
        const std::vector<renderer::frame::SectionVisibleLatency::Visible> visible =
            g_section_visible_latency.drain_visible();
        values.reserve(1 + visible.size() * 5);
        values.push_back(nanos(std::chrono::steady_clock::now()));
        for (const auto& section : visible) {
            values.push_back(static_cast<jlong>(section.dimension_hash));
            values.push_back(section.x);
            values.push_back(section.y);
            values.push_back(section.z);
            values.push_back(nanos(section.received));
        }
    } catch (...) {
        values.clear();
    }
    jlongArray result = env->NewLongArray(static_cast<jsize>(values.size()));
    if (result != nullptr && !values.empty()) {
        env->SetLongArrayRegion(result, 0, static_cast<jsize>(values.size()), values.data());
    }
    return result;
}

// One section cell of a dimension as a 64-bit key (chunk x and z within
// +-2^21, section y within +-2^19).
std::uint64_t section_cell_key(const int x, const int y, const int z) {
    return ((static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) & 0x3FFFFFu) << 42)
        | ((static_cast<std::uint64_t>(static_cast<std::uint32_t>(z)) & 0x3FFFFFu) << 20)
        | (static_cast<std::uint64_t>(static_cast<std::uint32_t>(y)) & 0xFFFFFu);
}

// The cells of a dimension a frame of `committed` can trace, built once per
// publication on the coverage caller (the bench), never on publication.
const std::unordered_set<std::uint64_t>& committed_traced_section_cells(
    const renderer::scene::CommittedSceneGeneration& committed,
    const std::string& dimension_text) {
    struct Cache {
        std::uint64_t world_generation = 0;
        std::uint64_t resource_generation = 0;
        std::uint64_t scene_generation = 0;
        std::string dimension_text;
        bool valid = false;
        std::unordered_set<std::uint64_t> cells;
    };
    thread_local Cache cache;
    if (cache.valid
        && cache.world_generation == committed.world_generation
        && cache.resource_generation == committed.resource_generation
        && cache.scene_generation == committed.scene_generation
        && cache.dimension_text == dimension_text) {
        return cache.cells;
    }
    cache.cells.clear();
    cache.cells.reserve(committed.active_slots.size());
    for (const NativeSectionProxySlot& slot : committed.active_slots) {
        if (slot.active && slot.non_empty && slot.dimension == dimension_text
            && slot.palette_resource_generation == committed.resource_generation
            && renderer::scene::section_proxy_trace_resources_ready(slot)) {
            cache.cells.insert(section_cell_key(slot.section_x, slot.section_y, slot.section_z));
        }
    }
    cache.world_generation = committed.world_generation;
    cache.resource_generation = committed.resource_generation;
    cache.scene_generation = committed.scene_generation;
    cache.dimension_text = dimension_text;
    cache.valid = true;
    return cache.cells;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_renderer_client_nativebridge_RendererNative_sectionCoverage(
    JNIEnv* env,
    jclass,
    jstring dimension,
    jintArray section_xyz) {
    std::array<jint, 4> counts{-1, -1, -1, -1};
    try {
        const jsize length = section_xyz == nullptr ? -1 : env->GetArrayLength(section_xyz);
        if (dimension != nullptr && length >= 0 && length % 3 == 0) {
            std::vector<jint> xyz(static_cast<std::size_t>(length));
            if (length > 0) {
                env->GetIntArrayRegion(section_xyz, 0, length, xyz.data());
            }
            if (!env->ExceptionCheck()) {
                // Packets name the dimension by the FNV-1a 64 hash of its
                // UTF-8 name (level.dimension().toString()).
                const std::uint64_t dimension_hash =
                    fnv64_string(k_fnv64_offset, jstring_to_string(env, dimension));
                const std::string dimension_text =
                    renderer::seam::packet_dimension_hash_text(dimension_hash);
                const std::shared_ptr<const renderer::scene::CommittedSceneGeneration> committed =
                    g_committed_scene_generation_owner.acquire();
                const std::unordered_set<std::uint64_t>& traced =
                    committed_traced_section_cells(*committed, dimension_text);
                // Sections outside a limited residency horizon around the
                // camera wait on the budget, not on the pipeline.
                const PriorityCamera camera = read_priority_camera();
                const int horizon = g_native_section_proxy_store.residency_horizon_ring();
                const bool horizon_applies = camera.available
                    && camera.dimension_hash == dimension_hash
                    && horizon != renderer::scene::kSectionResidencyUnlimitedHorizon;
                const int camera_x = camera_section_coordinate(camera.x);
                const int camera_z = camera_section_coordinate(camera.z);
                const auto over_budget = [&](const jint x, const jint z) {
                    return horizon_applies
                        && std::max(
                               std::llabs(static_cast<std::int64_t>(x) - camera_x),
                               std::llabs(static_cast<std::int64_t>(z) - camera_z))
                            > horizon;
                };
                jint unknown = 0;
                jint pending = 0;
                jint held_back = 0;
                jint pending_under_surface = 0;
                const auto note_pending = [&](const jint x, const jint y, const jint z) {
                    if (over_budget(x, z)) {
                        ++held_back;
                        return;
                    }
                    ++pending;
                    if (g_terrain_store.under_surface(dimension_hash, x, y, z)) {
                        ++pending_under_surface;
                    }
                };
                // Meshed sections no frame can trace: settled only if the
                // journal resolved them without a surface.
                std::vector<std::string> untraced;
                std::vector<std::array<jint, 3>> untraced_cells;
                for (std::size_t i = 0; i < xyz.size(); i += 3) {
                    const renderer::scene::TerrainCoverage coverage =
                        g_terrain_store.coverage(dimension_hash, xyz[i], xyz[i + 1], xyz[i + 2]);
                    if (coverage == renderer::scene::TerrainCoverage::Unknown) {
                        ++unknown;
                        continue;
                    }
                    if (coverage == renderer::scene::TerrainCoverage::SettledEmpty) {
                        continue;
                    }
                    if (coverage != renderer::scene::TerrainCoverage::Meshed) {
                        note_pending(xyz[i], xyz[i + 1], xyz[i + 2]);
                        continue;
                    }
                    if (traced.contains(section_cell_key(xyz[i], xyz[i + 1], xyz[i + 2]))) {
                        continue;
                    }
                    untraced.push_back(dimension_text + '|' + std::to_string(xyz[i]) + ','
                        + std::to_string(xyz[i + 1]) + ',' + std::to_string(xyz[i + 2]));
                    untraced_cells.push_back({xyz[i], xyz[i + 1], xyz[i + 2]});
                }
                const std::vector<std::uint8_t> resolved =
                    g_section_palette_admission_lane.resolved_without_surface_mask(
                        untraced,
                        committed->world_generation,
                        committed->resource_generation);
                for (std::size_t i = 0; i < resolved.size(); ++i) {
                    if (resolved[i] == 0) {
                        note_pending(untraced_cells[i][0], untraced_cells[i][1], untraced_cells[i][2]);
                    }
                }
                counts = {unknown, pending, held_back, pending_under_surface};
            }
        }
    } catch (...) {
        counts = {-1, -1, -1, -1};
    }
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        counts = {-1, -1, -1, -1};
    }
    jintArray result = env->NewIntArray(4);
    if (result != nullptr) {
        env->SetIntArrayRegion(result, 0, 4, counts.data());
    }
    return result;
}
