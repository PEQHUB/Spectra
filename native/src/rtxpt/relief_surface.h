#pragma once

#include "device/gpu_runtime.h"
#include "frame/frame_retire_queue.h"
#include "frame/world_rt_scene_selection.h"
#include "frame/world_rt_tlas.h"
#include "rtxpt/rtxpt_settings.h"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace renderer::rtxpt {

struct ReliefSurfaceInput {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    // The frame's submit slot. Acquire proved the slot's previous frame
    // retired, so what that frame recorded is done, and its host-visible
    // results are readable.
    std::uint32_t slot = 0;
    // Whether the previous update's trace commands reached the queue.
    bool previous_submitted = true;
    // The texture store's set (texture/texture_heap.h).
    VkDescriptorSet texture_set = VK_NULL_HANDLE;
    // The camera (m): the nearest sections are made first.
    double camera[3]{};
    // Spectra's Ultra relief (R2_SETTING_RELIEF = Ultra) with a depth, over
    // normal maps: the depth (m) the heights' whole range stands for
    // (rtxpt/rtxpt_settings.h). False gives back everything it made.
    bool active = false;
    float depth = 0.0f;
    // How a face is carved (R2_SETTING_RELIEF_FILTER).
    RtxptReliefFilter filter = RtxptReliefFilter::automatic;
    // Faces whose heights the loader worked out from their normal maps are
    // carved too (R2_SETTING_RELIEF_FROM_NORMALS).
    bool from_normals = false;
    // The angle a pixel of the camera's picture spans (rad).
    float pixel_angle = 0.0f;
    // The world loader holds its screen: no frame is shown, more sections
    // are made a frame, and the half pixel follows the settling view.
    bool loading = false;
};

// What the surface holds and has left out, for the log.
struct ReliefSurfaceStatus {
    // Sections whose faces are carved, the carved faces rays meet as shells,
    // and the bytes they hold.
    std::uint32_t sections = 0;
    std::uint64_t shells = 0;
    std::uint64_t bytes = 0;
    // Sections waiting to be made, or made again, and being made.
    std::uint32_t pending = 0;
    // Faces of the sections made with the pack's heights that stay flat: their
    // texture lies on them as no square of whole texels, a power of two of
    // them a side (RELIEF_WORD_OMITTED).
    std::uint64_t omitted_faces = 0;
    // Passes that found no memory, or that the frame which recorded them
    // never ran, since the start: the section waits and is tried again.
    std::uint64_t omitted_memory = 0;
    std::uint64_t lost = 0;
    // Sections made again since the start, because a neighbour changed.
    std::uint64_t remade = 0;

    bool operator==(const ReliefSurfaceStatus&) const = default;
};

// True geometry for Ultra's relief (Spectra's "Displacement"): every exposed
// face of a section's full opaque blocks whose texture has heights, the
// pack's own or, as the setting asks, those its normal map implies
// (texture/texture_loader.h, LoadedTexture::relief_bounds), laid on it as a
// square of whole texels, is carved (shaders/rtxpt/minecraft_relief_surface.hlsl).
// Each such face is a shell, the face's square by the deepest column into
// the block of its texture and of the faces of its direction carved beside
// it, a procedural primitive of a BLAS of the section's shells, whose solid
// rays find through a pyramid of its heights at the detail the camera's
// pixel resolves there (shaders/rtxpt/minecraft_relief_trace.hlsli): its
// columns, or the surface blended between them, as the setting carves it;
// what the block's other carved faces cut away; the steps down to it from
// the faces carved beside it; and the solid side of a neighbour its carving
// opens onto, as deep as the neighbour is solid there. Every other face such
// a block shows is a shell of its plane, cut where the carving cuts it. The
// section's triangles are a BLAS of their own (a BLAS holds one kind of
// geometry): its positions with the shells' quads NaN, so that their
// triangles are inactive and every other quad keeps its primitive index. The scene selection (frame/world_rt_scene_selection.h) overrides
// the section's instance and row with them, its shells an instance of their
// own, and rays meet the carving as surfaces of its own: silhouettes,
// shadows across blocks, reflections and bounces.
//
// What rests on a carved top as a plant does drops onto its carving, so that
// it stands in the ground and on air nowhere; a section with nothing of its
// own to carve is made for that alone.
//
// A face whose deepest column moves nothing in the camera's picture by half
// a pixel stays the flat face it is (a point h below a face D away moves by
// at most h / D rad), and a section with no face left to carve keeps its own
// BLAS: by the camera's cell of 16 m, so that every section decides a face
// alike, and decided again as the camera's cell changes for the sections it
// can change. Until those are made again a face at that limit may be carved
// on one side of a section's border and flat on the other.
//
// How a face is carved is read from the blocks two around it alone, its own
// section's and its neighbours' quads, so that every section decides alike
// and none waits for another's carving. A section is made in two frames, each
// recorded once the one before it retired: its blocks are classified, then
// its shells written and built into its BLAS, which rays meet once the frame
// that built it has retired. Neighbour changes keep the existing carving
// until retirement. Nearby replacements of the source mesh cannot keep
// the old row: they classify, build and publish before this frame's TLAS.
// A section the surface cannot make
// (no memory) stays flat, is counted, and is tried again.
class ReliefSurface {
public:
    ReliefSurface() = default;
    ReliefSurface(const ReliefSurface&) = delete;
    ReliefSurface& operator=(const ReliefSurface&) = delete;

    // False, with why, when its pipelines cannot be made. Not per frame.
    // `opacity_micromap` is the device's VK_EXT_opacity_micromap.
    bool create(const frame::WorldRtTlasDevice& device, VkDescriptorSetLayout texture_layout, bool opacity_micromap,
        std::string& error);
    // After the queue is idle: everything it holds goes at once, and the
    // overrides it made in `selection` are cleared.
    void destroy(const frame::WorldRtTlasDevice& device, frame::WorldRtSceneSelection* selection = nullptr);
    // A lost device's teardown: its objects are left to it, never destroyed.
    void abandon();
    bool ready() const { return layout_ != VK_NULL_HANDLE; }

    // Once a frame, before the section table and the TLAS take the
    // selection: reads back what finished, records the frame's passes into
    // input.cmd, and overrides in `selection` the sections whose carving a
    // frame that retired built; resources it lets go of are added to
    // `retired`, for the frame-retire queue to destroy when the frames that
    // could still read them have retired (never as upload staging buffers).
    // Throws only for a lost device.
    void update(const frame::WorldRtTlasDevice& device, const ReliefSurfaceInput& input,
        frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired);

    ReliefSurfaceStatus status() const { return status_; }

private:
    enum class Stage : std::uint8_t {
        // Nothing being made: the section has its carving, or none.
        idle,
        // Waiting for its classification, nearest first.
        waiting,
        classifying,
        classified,
        building,
    };

    struct Blas {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        device::BufferResource storage{};
        VkDeviceAddress address = 0;
    };
    // What rays meet: the carving's BLASes, of its triangles and of its
    // shells' boxes (none without a carved face); its shells and their boxes;
    // and where the section's plants were dropped onto the carving under
    // them, the positions its triangles were built from, which the hit
    // shaders read the plants' by.
    struct Carving {
        Blas flat{};
        Blas boxes{};
        device::BufferResource records{};
        device::BufferResource positions{};
        VkDeviceAddress records_address = 0;
        VkDeviceAddress positions_address = 0;
        std::uint32_t shells = 0;
        VkDeviceSize bytes = 0;
    };

    // A section's buffers while it is made: the GPU's words, the host's copy
    // of their header and the halo, kept for the next section once its passes
    // retired; then the build's inputs and the carving being built.
    struct Work {
        device::BufferResource control{};
        device::BufferResource readback{};
        device::BufferResource halo{};
    };
    struct Job {
        Work work{};
        device::BufferResource flat_copy{};
        device::BufferResource scratch{};
        Carving next{};
        // A same-frame build is already in live. Only its counts and
        // transient buffers still wait for retirement.
        bool published = false;
        // The 27 sections the halo was populated from, a bit each.
        std::uint32_t present = 0;
        // The camera's cell and half pixel its faces were decided by, which
        // its shells are written by too.
        struct { int cell[3]; std::uint32_t limit_bits; } view{};
    };

    struct Section {
        Stage stage = Stage::waiting;
        std::uint32_t custom_index = 0;
        // What it is made from: the slot's BLAS, what that names its
        // triangles' opacity by, and row, and its section coord.
        VkDeviceAddress source_blas = 0;
        scene::SectionOpacityReference opacity{};
        scene::GpuSectionHitEntry flat_row{};
        int coord[3]{};
        std::uint32_t quad_count = 0;
        // The frame the stage's passes were recorded in.
        std::uint32_t slot = 0;
        std::uint64_t serial = 0;
        // What the classification found: its shells, its own blocks that
        // rest on a carved top (RELIEF_WORD_DEPENDENTS), and its faces with
        // heights that stay flat (RELIEF_WORD_OMITTED).
        std::uint32_t shells = 0;
        std::uint32_t corners = 0;
        std::uint32_t dependents = 0;
        std::uint32_t omitted = 0;
        // RELIEF_WORD_HEIGHTS_MOST and _LEAST: 0 with no face to carve at
        // any distance.
        std::uint32_t heights_most = 0;
        std::uint32_t heights_least = 0;
        bool any_hit = false;
        bool translucent = false;
        bool overridden = false;
        bool replaced = false;
        // It or a neighbour changed while it was being made: made again once
        // it is.
        bool again = false;
        // In the waiting list (waiting_), and among its nearest.
        bool listed = false;
        bool candidate = false;
        std::unique_ptr<Job> job;
        // The carving rays meet.
        Carving live{};
    };

    struct Candidate {
        std::uint32_t custom_index = 0;
        double distance = 0.0;
        bool immediate = false;
    };

    struct Recording;

    void retire_job(Section& section, frame::FrameRetireBatch& retired);
    void spare_work(Section& section, frame::FrameRetireBatch& retired);
    static void retire_carving(Carving& carving, frame::FrameRetireBatch& retired);
    void drop_override(Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired);
    void release(Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired);
    static void destroy_now(const frame::WorldRtTlasDevice& device, Section& section);
    void set_waiting(Section& section);
    void track(const frame::WorldRtSceneSelection& selection, std::uint32_t custom_index);
    void neighbors_changed(const frame::WorldRtSceneSelection& selection, const int (&coord)[3]);
    void restart(frame::WorldRtSceneSelection& selection, Section& section, frame::FrameRetireBatch& retired);
    void sync(frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired);
    void read_classification(Section& section, const std::uint32_t* header);
    bool publish(Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired);
    bool finish_classification(Section& section, frame::WorldRtSceneSelection& selection,
        frame::FrameRetireBatch& retired);
    bool finish_build(Section& section, frame::WorldRtSceneSelection& selection, frame::FrameRetireBatch& retired);
    void view_moved(const ReliefSurfaceInput& input);
    void sweep(const ReliefSurfaceInput& input);
    bool take_work(const frame::WorldRtTlasDevice& device, Work& work);
    bool begin_classification(const frame::WorldRtTlasDevice& device, const ReliefSurfaceInput& input,
        Recording& recording, const frame::WorldRtSceneSelection& selection, Section& section);
    bool begin_build(const frame::WorldRtTlasDevice& device, const ReliefSurfaceInput& input, Recording& recording,
        Section& section, bool immediate = false);
    // The frame's builds and classifications, begun above, into its commands.
    void record(const frame::WorldRtTlasDevice& device, Recording& recording);

    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline populate_halo_ = VK_NULL_HANDLE;
    VkPipeline classify_blocks_ = VK_NULL_HANDLE;
    VkPipeline emit_shells_ = VK_NULL_HANDLE;
    VkPipeline flat_copy_ = VK_NULL_HANDLE;
    bool opacity_micromap_ = false;
    std::unordered_map<std::uint32_t, Section> sections_;
    // The selection's revision the sections were last brought up to, and
    // whether they are: false makes them all again from the selection.
    std::uint64_t revision_ = 0;
    bool synced_ = false;
    // The settings the sections are made for.
    std::uint32_t depth_bits_ = 0;
    RtxptReliefFilter filter_ = RtxptReliefFilter::automatic;
    bool from_normals_ = false;
    // The camera's cell and the half pixel (rad, float bits) the faces too
    // shallow to show are told by (view_moved).
    int view_cell_[3]{};
    std::uint32_t view_limit_bits_ = 0;
    // The waiting sections, a part of them looked at a frame for the
    // nearest, which are kept; and the sections being made.
    std::vector<std::uint32_t> waiting_;
    std::size_t sweep_cursor_ = 0;
    std::vector<Candidate> candidates_;
    std::vector<std::uint32_t> working_;
    // Work buffers whose passes retired, for the next sections, and how
    // many are kept.
    std::vector<Work> spare_;
    std::size_t spare_limit_ = 0;
    // Frames it has been updated in, and the frame before which no pass is
    // tried again, after one found no memory.
    std::uint64_t serial_ = 0;
    std::uint64_t retry_after_ = 0;
    std::uint32_t waiting_count_ = 0;
    ReliefSurfaceStatus status_{};
};

}  // namespace renderer::rtxpt
