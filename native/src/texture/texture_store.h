#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "asset/ctm_rules.h"
#include "asset/resource_id.h"
#include "device/gpu_runtime.h"
#include "texture_heap.h"
#include "texture_loader.h"

namespace renderer::asset {
class ResourcePackStack;
}

// Every texture one resource generation draws, with its LabPBR maps and
// emissive layer, loaded once and shared by every section, block entity and
// frame that shows it (G1 item 5: textures live in bindless image arrays, not
// per section).
//
// Images go into pages: 2D arrays of one size, format and mip count, a frame
// of an animation per layer, so thousands of 32x32 tiles take a few
// descriptors and no per-image allocation. A texture's record (GpuTextureRecord,
// shaders/world_rt_textures.glsl) names the page and first layer of each of its
// images, and for an animated image its tick table: the frame, the next frame
// and the blend for every client tick of its period, as SpriteContents plays it.
//
// Uploads run on the build queue and signal the texture timeline; whatever
// draws a texture waits on its upload's value first (the build lanes in their
// submissions, frames and their bakes through their completed-value waits).
//
// A store lives while anything that can be drawn holds it; the last holder
// releases it through the frame-retire queue, so its pages outlive every frame
// that sampled them.

namespace renderer::texture {

// Store-wide limits; past them a texture reads as the missing texture, and an
// animation as its first frame, counted.
constexpr std::uint32_t kMaxStoreTextures = 65536;
constexpr std::uint32_t kMaxAnimationWords = 1u << 20;
constexpr std::uint32_t kMaxAnimationTicks = 65536;
// Slot 0: the missing-texture checkerboard, the texture of this id, which no
// pack has: what Minecraft's atlases give for a sprite they lack.
constexpr std::uint32_t kMissingTextureSlot = 0;
constexpr char kMissingTextureId[] = "radser2:missing";

constexpr std::uint32_t kNoAnimation = 0xFFFFFFFFu;
constexpr std::uint32_t kNoPageLayer = 0xFFFFFFFFu;

// std430, mirrored by shaders/world_rt_textures.glsl.
struct GpuTextureImage {
    // Heap page slot in bits 0-11 and first layer in bits 12-23, or
    // kNoPageLayer for no image.
    std::uint32_t page_layer = kNoPageLayer;
    // Word offset of the image's tick table in the store's animation buffer,
    // or kNoAnimation: then its first layer is all there is.
    std::uint32_t animation = kNoAnimation;
};

constexpr std::uint32_t kTextureFlagMissing = 1u;
constexpr std::uint32_t kTextureFlagCutout = 2u;
constexpr std::uint32_t kTextureFlagTranslucent = 4u;
// The specular map is RADSER2's own (R2_SOURCE_RADSER2_MATERIALS): its
// emission only marks which texels of an emitting block glow.
constexpr std::uint32_t kTextureFlagRadser2Specular = 8u;
// The normal map's heights (its alpha) were worked out from its slopes, its
// pack giving none (relief_from_normals.h).
constexpr std::uint32_t kTextureFlagDerivedRelief = 16u;
// The texture does not wrap onto itself across [0, 1] (e.g. a CTM repeat tile).
constexpr std::uint32_t kTextureFlagNonTiling = 32u;
// The texture is a stitched W x H CTM repeat sheet whose full [0, 1] domain
// wraps seamlessly across individual block sub-rects.
constexpr std::uint32_t kTextureFlagWrapSheet = 64u;

struct GpuTextureRecord {
    GpuTextureImage albedo;
    GpuTextureImage normal;
    GpuTextureImage specular;
    GpuTextureImage emissive;
    std::uint32_t flags = 0;
    // LoadedTexture::relief_depth, kept with the normal map that has it.
    std::uint32_t relief_depth = 0;
    // The page slot and layer of LoadedTexture::relief_bounds, as an image's
    // page_layer, or kNoPageLayer.
    std::uint32_t relief_bounds = kNoPageLayer;
    std::uint32_t reserved = 0;
};
static_assert(sizeof(GpuTextureRecord) == 48, "texture record GPU stride changed");

// What meshing knows of a texture.
struct TextureFacts {
    std::uint32_t flags = 0;
    // The albedo's frame size in texels.
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    // The specular map emits somewhere (an alpha below 255 in some frame).
    bool specular_emits = false;
};

// Per texel of level 0 of a texture's albedo, the least and the most alpha
// over its frames: what world_rt.rahit's cut-out test can read there in any
// frame, or blend of two (section_opacity_micromap.h). Row-major, width by
// height of a frame.
struct TextureAlphaRange {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> least;
    std::vector<std::uint8_t> most;
};

// Level 0 of a texture's albedo (its first frame) and of every frame of its
// specular map, in LabPBR 1.3 encoding: what the section light builder reads.
struct TextureTexels {
    Rgba8Image albedo;
    std::vector<Rgba8Image> specular_frames;
};

// The build queue and everything texture uploads share across stores, for
// the renderer's lifetime.
class TextureUploads {
public:
    TextureUploads() = default;
    TextureUploads(const TextureUploads&) = delete;
    TextureUploads& operator=(const TextureUploads&) = delete;
    ~TextureUploads();

    // `runtime` names the build queue, its family, the queue-submit mutex
    // and the allocator; the uploads get a command pool of their own.
    bool create(const device::GpuRuntimeContext& runtime, float max_anisotropy);
    void destroy();

    TextureHeap& heap() { return heap_; }
    VkSemaphore timeline() const { return timeline_.semaphore; }
    std::uint64_t completed_value();
    // Blocks until the texture timeline reaches `value`.
    void wait(std::uint64_t value);

private:
    friend class TextureStore;
    struct InFlight {
        std::uint64_t value = 0;
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        device::BufferResource staging{};
    };

    // Uploads mutex held: frees the staging and command buffers of finished
    // uploads.
    void reclaim_locked(std::uint64_t completed);
    // The device is lost: nothing may be destroyed or waited for.
    bool device_blocked() const;

    device::GpuRuntimeContext runtime_{};
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    device::TimelineSemaphore timeline_{};
    TextureHeap heap_;
    std::mutex mutex_;
    std::uint64_t next_value_ = 0;
    std::vector<InFlight> in_flight_;
};

struct TextureStoreCounters {
    std::uint64_t textures = 0;
    std::uint64_t missing = 0;
    std::uint64_t over_capacity = 0;
    std::uint64_t unreadable_images = 0;
    std::uint64_t rejected_maps = 0;
    std::uint64_t pages = 0;
    std::uint64_t page_bytes = 0;
    std::uint64_t uploads = 0;
    std::uint64_t upload_bytes = 0;
    std::uint64_t animations_omitted = 0;
    std::uint64_t images_omitted = 0;
    // Textures whose upload could not be submitted (no staging memory, a
    // failed command buffer); they read as no image.
    std::uint64_t failed_uploads = 0;
    // The store's record buffers could not be made: nothing uploads.
    std::uint64_t without_records = 0;
};

class TextureStore : public std::enable_shared_from_this<TextureStore> {
public:
    // Without uploads (a test's), or when its record buffers cannot be
    // made (counted), textures load and report their facts but never reach
    // a GPU; rows then name no records and show material colours.
    TextureStore(std::shared_ptr<const asset::ResourcePackStack> packs, TextureUploads* uploads);
    ~TextureStore();
    TextureStore(const TextureStore&) = delete;
    TextureStore& operator=(const TextureStore&) = delete;

    // The texture's slot, loading it on first use; any thread, never throws.
    // Concurrent first uses load once and the others wait for it.
    std::uint32_t acquire(asset::TextureHandle texture);
    const TextureFacts& facts(std::uint32_t slot) const;
    // The alpha range of the image the shaders sample, from the load: none
    // for a texture whose texels are all opaque (no kTextureFlagCutout or
    // kTextureFlagTranslucent in its facts), where there was no memory for
    // it, or where the shaders read no image (its upload failed, or no page
    // held its albedo). Any thread, once the slot's upload is submitted.
    const TextureAlphaRange* alpha_range(std::uint32_t slot) const;

    // Uploads every slot not yet uploaded and returns the texture timeline
    // value that covers them all (0: nothing to wait for). Any thread.
    std::uint64_t upload(std::span<const std::uint32_t> slots);
    // Whether the slot's upload has finished on the GPU.
    bool resident(std::uint32_t slot);

    // A hold of the frames that may still sample the store
    // (scene/section_store.h, move_texture_store_to_frame_retire_batch): the
    // store keeps itself alive, without allocating, until the last hold is
    // released. The store must be owned by a shared_ptr.
    void hold() noexcept {
        std::lock_guard<std::mutex> lock(holds_mutex_);
        if (holds_++ == 0) {
            held_self_ = weak_from_this().lock();
        }
    }
    void release_hold() noexcept {
        std::shared_ptr<TextureStore> last;
        {
            std::lock_guard<std::mutex> lock(holds_mutex_);
            if (holds_ > 0 && --holds_ == 0) {
                last = std::move(held_self_);
            }
        }
    }
    // The slot's level-0 texels, read again from the packs the first time
    // they are asked for and kept: only emitters need them. None for a
    // texture whose upload failed.
    std::shared_ptr<const TextureTexels> texels(std::uint32_t slot);

    // Unique among every store the process makes.
    std::uint64_t id() const { return id_; }
    // The texture timeline upload() values are on; none without uploads.
    VkSemaphore timeline() const { return uploads_ != nullptr ? uploads_->timeline() : VK_NULL_HANDLE; }
    VkDeviceAddress records_address() const { return records_address_; }
    VkDeviceAddress animations_address() const { return animations_address_; }
    TextureStoreCounters counters();
    // The packs' connected-texture rules, read on first use; any thread,
    // never throws.
    std::shared_ptr<const asset::CtmRules> ctm_rules();
    // The same once read, else null; never reads them.
    std::shared_ptr<const asset::CtmRules> ctm_rules_if_read() const;
    // Reading them failed, so none apply.
    bool ctm_rules_failed() const { return ctm_failed_.load(std::memory_order_relaxed); }

private:
    struct Slot {
        std::atomic<bool> loaded{false};
        TextureFacts facts;
        // Until it is uploaded.
        std::unique_ptr<LoadedTexture> pending;
        std::uint64_t upload_value = 0;
        // Its upload could not be submitted. It reads as no image for the
        // store's life: its record may already be in a frame in flight, so it
        // is never written again; and it has no texels, so no light is built
        // from what no surface shows.
        std::atomic<bool> failed{false};
        // An image its upload could not place in a page: it reads as no
        // image, so its texels give no light either.
        std::atomic<bool> albedo_omitted{false};
        std::atomic<bool> specular_omitted{false};
        asset::TextureHandle texture = asset::kNoTexture;
        // Set before the slot is published as loaded; never changes after.
        std::shared_ptr<const TextureAlphaRange> alpha_range;
        // Under texels_mutex_.
        std::shared_ptr<const TextureTexels> texels;
    };
    struct Page {
        device::ImageResource image{};
        std::uint32_t heap_slot = kNoTexturePage;
        std::uint32_t capacity = 0;
        std::uint32_t used = 0;
        // A submitted upload has taken the whole page from undefined to
        // GENERAL. Until then the first upload that writes it does that.
        bool initialized = false;
    };
    struct PageKey {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::uint32_t mips = 0;
        VkFormat format = VK_FORMAT_UNDEFINED;
        auto operator<=>(const PageKey&) const = default;
    };

    void load(std::uint32_t slot, asset::TextureHandle texture);
    // Upload mutex held: the image's layers in a page, created as needed;
    // kNoPageLayer when it cannot be placed.
    std::uint32_t place_locked(const LoadedImage& image, VkFormat format, std::uint32_t& page_index);
    std::uint32_t animation_locked(const LoadedImage& image);

    std::shared_ptr<const asset::ResourcePackStack> packs_;
    std::once_flag ctm_once_;
    std::shared_ptr<const asset::CtmRules> ctm_;
    std::atomic<bool> ctm_read_{false};
    std::atomic<bool> ctm_failed_{false};
    TextureUploads* uploads_ = nullptr;
    std::uint64_t id_ = 0;
    PackMaterialSettings settings_;

    // Slots never move: the array is made whole, and a slot is handed out
    // once and then only read or, under the uploads mutex, uploaded.
    std::unique_ptr<Slot[]> slots_;
    std::mutex slots_mutex_;
    std::condition_variable loaded_;
    std::unordered_map<asset::TextureHandle, std::uint32_t> slot_by_texture_;
    std::uint32_t slot_count_ = 0;
    std::mutex texels_mutex_;

    // Under uploads_.mutex_.
    std::map<PageKey, std::vector<std::uint32_t>> pages_by_key_;
    std::vector<Page> pages_;
    device::BufferResource records_{};
    device::BufferResource animations_{};
    VkDeviceAddress records_address_ = 0;
    VkDeviceAddress animations_address_ = 0;
    std::uint32_t animation_words_ = 0;
    std::uint64_t last_upload_value_ = 0;
    TextureStoreCounters counters_{};

    std::mutex holds_mutex_;
    std::uint64_t holds_ = 0;
    std::shared_ptr<TextureStore> held_self_;
};

// Uploads, store by store in one call each, the slots each batch member
// draws (stores[i] draws *slots[i]; a null store draws nothing) and returns
// the texture timeline value that covers them all. Device loss throws.
device::TimelineWait upload_texture_batches(
    std::span<TextureStore* const> stores,
    std::span<const std::vector<std::uint32_t>* const> slots);

}  // namespace renderer::texture
