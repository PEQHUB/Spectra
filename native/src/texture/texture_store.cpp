#include "texture_store.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "asset/resource_pack_stack.h"

namespace renderer::texture {
namespace {

constexpr VkFormat kColourFormat = VK_FORMAT_R8G8B8A8_SRGB;
constexpr VkFormat kDataFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr std::uint32_t kMaxPageLayers = 2048;
// A page holds about this many bytes, so an emptyish last page wastes little.
constexpr std::uint64_t kPageBytes = 16ull << 20;
constexpr std::uint32_t kPageSlotBits = 12;
constexpr std::uint32_t kLayerBits = 12;

std::uint64_t chain_bytes(const MipChain& chain) {
    std::uint64_t bytes = 0;
    for (const Rgba8Image& level : chain) {
        bytes += level.texels.size();
    }
    return bytes;
}

std::uint64_t image_bytes(const LoadedImage& image) {
    std::uint64_t bytes = 0;
    for (const MipChain& layer : image.layers) {
        bytes += chain_bytes(layer);
    }
    return bytes;
}

// LabPBR 1.3: specular alpha 1 to 254 emits; 0 emits nothing and 255 is no
// emission at all.
bool emits(const LoadedImage& specular) {
    for (const MipChain& layer : specular.layers) {
        const std::vector<std::uint8_t>& texels = layer.front().texels;
        for (std::size_t i = 3; i < texels.size(); i += 4) {
            if (texels[i] > 0 && texels[i] < 255) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

TextureUploads::~TextureUploads() {
    destroy();
}

bool TextureUploads::create(const device::GpuRuntimeContext& runtime, const float max_anisotropy) {
    destroy();
    runtime_ = runtime;
    try {
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool.queueFamilyIndex = runtime.queue_family;
        if (vkCreateCommandPool(runtime.device, &pool, nullptr, &command_pool_) != VK_SUCCESS) {
            destroy();
            return false;
        }
        runtime_.command_pool = &command_pool_;
        timeline_ = device::create_timeline_semaphore(runtime_, 0);
        if (!heap_.create(runtime.device, max_anisotropy)) {
            destroy();
            return false;
        }
    } catch (...) {
        destroy();
        return false;
    }
    return true;
}

bool TextureUploads::device_blocked() const {
    return runtime_.terminal_blocked != nullptr && runtime_.terminal_blocked(runtime_.callback_user);
}

void TextureUploads::destroy() {
    if (runtime_.device == VK_NULL_HANDLE) {
        return;
    }
    if (device_blocked()) {
        // Lost with the device.
        in_flight_.clear();
        heap_.abandon();
        runtime_ = {};
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (InFlight& upload : in_flight_) {
            device::destroy_buffer(runtime_, upload.staging);
        }
        in_flight_.clear();
    }
    heap_.destroy();
    if (timeline_.semaphore != VK_NULL_HANDLE) {
        device::destroy_timeline_semaphore(runtime_, timeline_);
    }
    if (command_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(runtime_.device, command_pool_, nullptr);
        command_pool_ = VK_NULL_HANDLE;
    }
    runtime_ = {};
}

std::uint64_t TextureUploads::completed_value() {
    if (timeline_.semaphore == VK_NULL_HANDLE) {
        return 0;
    }
    std::uint64_t value = 0;
    return vkGetSemaphoreCounterValue(runtime_.device, timeline_.semaphore, &value) == VK_SUCCESS ? value : 0;
}

void TextureUploads::wait(const std::uint64_t value) {
    if (value == 0 || timeline_.semaphore == VK_NULL_HANDLE) {
        return;
    }
    device::wait_timeline_semaphore(runtime_, timeline_, value, "texture upload");
}

void TextureUploads::reclaim_locked(const std::uint64_t completed) {
    for (auto it = in_flight_.begin(); it != in_flight_.end();) {
        if (it->value > completed) {
            ++it;
            continue;
        }
        vkFreeCommandBuffers(runtime_.device, command_pool_, 1, &it->command_buffer);
        device::destroy_buffer(runtime_, it->staging);
        it = in_flight_.erase(it);
    }
}

TextureStore::TextureStore(std::shared_ptr<const asset::ResourcePackStack> packs, TextureUploads* uploads)
    : packs_(std::move(packs)), uploads_(uploads) {
    static std::atomic<std::uint64_t> next_id{1};
    id_ = next_id.fetch_add(1, std::memory_order_relaxed);
    if (packs_) {
        settings_ = PackMaterialSettings::read(*packs_);
    }
    // Records and tick tables are written by the host when a texture
    // uploads and read by the shaders through their device addresses.
    if (uploads_ != nullptr) {
        const VkBufferUsageFlags usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        try {
            records_ = device::create_buffer(
                uploads_->runtime_, sizeof(GpuTextureRecord) * kMaxStoreTextures, usage, host);
            animations_ = device::create_buffer(
                uploads_->runtime_, sizeof(std::uint32_t) * kMaxAnimationWords, usage, host);
            records_address_ = device::buffer_address(uploads_->runtime_, records_);
            animations_address_ = device::buffer_address(uploads_->runtime_, animations_);
            std::memset(records_.mapped, 0xFF, sizeof(GpuTextureRecord) * kMaxStoreTextures);
        } catch (...) {
            if (!uploads_->device_blocked()) {
                device::destroy_buffer(uploads_->runtime_, records_);
                device::destroy_buffer(uploads_->runtime_, animations_);
            }
            records_ = {};
            animations_ = {};
            records_address_ = 0;
            animations_address_ = 0;
            uploads_ = nullptr;
            counters_.without_records = 1;
        }
    }
    slots_ = std::make_unique<Slot[]>(kMaxStoreTextures);
    // Slot 0 is the missing texture, whatever asks for it: no pack has a
    // texture without a name.
    Slot& missing = slots_[kMissingTextureSlot];
    missing.pending = std::make_unique<LoadedTexture>(load_texture(*packs_, settings_, kMissingTextureId));
    missing.facts.flags = kTextureFlagMissing;
    missing.facts.width = missing.pending->albedo.frame_width;
    missing.facts.height = missing.pending->albedo.frame_height;
    missing.loaded.store(true, std::memory_order_release);
    slot_by_texture_.emplace(asset::intern_texture(kMissingTextureId), kMissingTextureSlot);
    slot_count_ = 1;
}

TextureStore::~TextureStore() {
    if (uploads_ == nullptr || uploads_->device_blocked()) {
        return;
    }
    // The last holder released the store through the frame-retire queue, so
    // no frame in flight samples it; an upload may still be on the GPU.
    std::uint64_t last_upload = 0;
    {
        std::lock_guard<std::mutex> lock(uploads_->mutex_);
        last_upload = last_upload_value_;
    }
    try {
        uploads_->wait(last_upload);
    } catch (const device::VulkanDeviceLostError& lost) {
        // The device is lost: the renderer stops on it, and the pages go
        // with the device.
        if (uploads_->runtime_.mark_device_blocked != nullptr) {
            uploads_->runtime_.mark_device_blocked(uploads_->runtime_.callback_user, lost.what());
        }
        return;
    } catch (...) {
        // When the upload ends is unknown: its pages, slots and buffers stay
        // rather than be freed under it.
        return;
    }
    for (Page& page : pages_) {
        if (page.heap_slot != kNoTexturePage) {
            uploads_->heap_.release(page.heap_slot);
        }
        device::destroy_image(uploads_->runtime_, page.image);
    }
    device::destroy_buffer(uploads_->runtime_, records_);
    device::destroy_buffer(uploads_->runtime_, animations_);
}

std::uint32_t TextureStore::acquire(const asset::TextureHandle texture) {
    std::uint32_t slot = kMissingTextureSlot;
    bool load_here = false;
    {
        std::unique_lock<std::mutex> lock(slots_mutex_);
        const auto it = slot_by_texture_.find(texture);
        if (it != slot_by_texture_.end()) {
            slot = it->second;
        } else if (slot_count_ >= kMaxStoreTextures) {
            ++counters_.over_capacity;
            return kMissingTextureSlot;
        } else {
            slot = slot_count_++;
            slot_by_texture_.emplace(texture, slot);
            load_here = true;
        }
        if (!load_here) {
            Slot& entry = slots_[slot];
            loaded_.wait(lock, [&] { return entry.loaded.load(std::memory_order_acquire); });
            return slot;
        }
    }
    load(slot, texture);
    return slot;
}

void TextureStore::load(const std::uint32_t slot, const asset::TextureHandle texture) {
    std::unique_ptr<LoadedTexture> loaded;
    TextureFacts facts;
    std::shared_ptr<const TextureAlphaRange> alpha;
    bool unreadable = false;
    try {
        const auto ctm = ctm_rules_if_read();
        const asset::CtmRule* const repeat_rule = ctm != nullptr ? ctm->find_repeat_sheet(texture) : nullptr;
        loaded = std::make_unique<LoadedTexture>(repeat_rule != nullptr
                ? load_ctm_repeat_sheet(*packs_, settings_, *repeat_rule)
                : load_texture(*packs_, settings_, asset::texture_id(texture)));
        facts.flags = (loaded->missing ? kTextureFlagMissing : 0u) | (loaded->alpha_cutout ? kTextureFlagCutout : 0u)
            | (loaded->alpha_translucent ? kTextureFlagTranslucent : 0u)
            | (loaded->specular_from_radser2_materials ? kTextureFlagRadser2Specular : 0u)
            | (loaded->relief_derived ? kTextureFlagDerivedRelief : 0u)
            | (loaded->non_tiling ? kTextureFlagNonTiling : 0u)
            | (loaded->wrap_sheet ? kTextureFlagWrapSheet : 0u);
        facts.specular_emits = loaded->specular.valid() && emits(loaded->specular);
        facts.width = loaded->albedo.frame_width;
        facts.height = loaded->albedo.frame_height;
    } catch (...) {
        // Out of memory decoding it: counted with the unreadable images. Its
        // slot gets no record, so the hit shader shows the missing texture.
        loaded.reset();
        facts = TextureFacts{kTextureFlagMissing, false};
        unreadable = true;
    }
    if (loaded && (loaded->alpha_cutout || loaded->alpha_translucent)) {
        try {
            auto range = std::make_shared<TextureAlphaRange>();
            range->width = loaded->albedo.frame_width;
            range->height = loaded->albedo.frame_height;
            const std::size_t texels = static_cast<std::size_t>(range->width) * range->height;
            range->least.assign(texels, 255);
            range->most.assign(texels, 0);
            for (const MipChain& frame : loaded->albedo.layers) {
                const Rgba8Image& level0 = frame.front();
                if (level0.width != range->width || level0.height != range->height
                    || level0.texels.size() < texels * 4u) {
                    throw std::runtime_error("texture-alpha-frame-size");
                }
                for (std::size_t i = 0; i < texels; ++i) {
                    const std::uint8_t a = level0.texels[i * 4u + 3u];
                    range->least[i] = std::min(range->least[i], a);
                    range->most[i] = std::max(range->most[i], a);
                }
            }
            alpha = std::move(range);
        } catch (...) {
            // None: its cut-outs stay the any-hit shader's to decide.
            alpha.reset();
        }
    }
    std::lock_guard<std::mutex> lock(slots_mutex_);
    Slot& entry = slots_[slot];
    entry.facts = std::move(facts);
    entry.alpha_range = std::move(alpha);
    entry.pending = std::move(loaded);
    entry.texture = texture;
    counters_.unreadable_images += unreadable ? 1u : 0u;
    if (entry.pending) {
        counters_.unreadable_images += entry.pending->unreadable_images;
        counters_.rejected_maps += entry.pending->rejected_maps;
        counters_.missing += entry.pending->missing;
    }
    ++counters_.textures;
    entry.loaded.store(true, std::memory_order_release);
    loaded_.notify_all();
}

const TextureFacts& TextureStore::facts(const std::uint32_t slot) const {
    // Slots are only ever appended; a loaded slot's facts never change.
    return slots_[slot].facts;
}

const TextureAlphaRange* TextureStore::alpha_range(const std::uint32_t slot) const {
    const Slot& entry = slots_[slot];
    if (entry.failed.load(std::memory_order_acquire) || entry.albedo_omitted.load(std::memory_order_acquire)) {
        return nullptr;
    }
    return entry.alpha_range.get();
}

std::uint32_t TextureStore::place_locked(const LoadedImage& image, const VkFormat format, std::uint32_t& page_index) {
    const std::uint32_t layers = static_cast<std::uint32_t>(image.layers.size());
    const PageKey key{image.frame_width, image.frame_height, static_cast<std::uint32_t>(image.layers.front().size()), format};
    std::vector<std::uint32_t>& candidates = pages_by_key_[key];
    for (const std::uint32_t index : candidates) {
        Page& page = pages_[index];
        if (page.capacity - page.used >= layers) {
            page_index = index;
            const std::uint32_t first = page.used;
            page.used += layers;
            return page.heap_slot | (first << kPageSlotBits);
        }
    }
    const std::uint64_t layer_bytes = std::max<std::uint64_t>(1, chain_bytes(image.layers.front()));
    const std::uint32_t capacity = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
        std::max<std::uint64_t>(layers, kPageBytes / layer_bytes), 1, kMaxPageLayers));
    if (layers > capacity) {
        return kNoPageLayer;
    }
    Page page;
    page.capacity = capacity;
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = VkExtent3D{key.width, key.height, 1};
    info.mipLevels = key.mips;
    info.arrayLayers = capacity;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    try {
        page.image = uploads_->runtime_.allocator->create_image(info);
        VkImageViewCreateInfo view{};
        view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view.image = page.image.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        view.format = format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, key.mips, 0, capacity};
        if (vkCreateImageView(uploads_->runtime_.device, &view, nullptr, &page.image.view) != VK_SUCCESS) {
            device::destroy_image(uploads_->runtime_, page.image);
            return kNoPageLayer;
        }
    } catch (...) {
        // The memory budget refused it.
        if (page.image.image != VK_NULL_HANDLE) {
            device::destroy_image(uploads_->runtime_, page.image);
        }
        return kNoPageLayer;
    }
    page.heap_slot = uploads_->heap_.acquire(page.image.view);
    if (page.heap_slot == kNoTexturePage || page.heap_slot >= (1u << kPageSlotBits) - 1u) {
        if (page.heap_slot != kNoTexturePage) {
            uploads_->heap_.release(page.heap_slot);
        }
        device::destroy_image(uploads_->runtime_, page.image);
        return kNoPageLayer;
    }
    page.used = layers;
    ++counters_.pages;
    counters_.page_bytes += layer_bytes * capacity;
    page_index = static_cast<std::uint32_t>(pages_.size());
    candidates.push_back(page_index);
    pages_.push_back(page);
    return page.heap_slot;
}

// The image's tick table, as SpriteContents.AnimationState plays it: for
// every client tick of the period, the image frame shown (bits 0-10), the
// next one (bits 11-21), and subFrame / time in whole thousandths, as
// drawToAtlas passes it (bits 22-31). The table's first word is the period.
std::uint32_t TextureStore::animation_locked(const LoadedImage& image) {
    if (!image.animation || image.animation->frames.size() < 2) {
        return kNoAnimation;
    }
    const TextureAnimation& animation = *image.animation;
    if (animation.period > kMaxAnimationTicks || animation.image_frames > 2048
        || animation_words_ + 1 + animation.period > kMaxAnimationWords) {
        ++counters_.animations_omitted;
        return kNoAnimation;
    }
    const std::uint32_t offset = animation_words_;
    auto* const words = static_cast<std::uint32_t*>(animations_.mapped) + offset;
    words[0] = static_cast<std::uint32_t>(animation.period);
    for (std::uint64_t tick = 0; tick < animation.period; ++tick) {
        const TextureAnimationState state = texture_animation_state(animation, tick);
        const std::uint32_t blend = static_cast<std::uint32_t>(std::lround(state.blend * 1000.0f));
        words[1 + tick] = (state.frame & 0x7FFu) | ((state.next & 0x7FFu) << 11u) | (std::min(blend, 1023u) << 22u);
    }
    animation_words_ += 1 + static_cast<std::uint32_t>(animation.period);
    return offset;
}

std::uint64_t TextureStore::upload(const std::span<const std::uint32_t> slots) {
    if (uploads_ == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(uploads_->mutex_);
    uploads_->reclaim_locked(uploads_->completed_value());
    std::uint64_t wait_value = 0;

    struct Copy {
        std::uint32_t page = 0;
        std::uint32_t first_layer = 0;
        const LoadedImage* image = nullptr;
    };
    std::vector<Copy> copies;
    std::vector<std::uint32_t> uploading;
    std::vector<GpuTextureRecord> records;
    std::vector<std::pair<bool, bool>> omitted;
    std::vector<std::uint32_t> saved_page_used(pages_.size());
    for (std::size_t p = 0; p < pages_.size(); ++p) {
        saved_page_used[p] = pages_[p].used;
    }
    const std::uint32_t saved_animation_words = animation_words_;
    std::uint64_t staging_bytes = 0;
    for (const std::uint32_t index : slots) {
        if (index >= kMaxStoreTextures) {
            continue;
        }
        Slot& slot = slots_[index];
        if (!slot.loaded.load(std::memory_order_acquire)) {
            continue;
        }
        if (slot.upload_value != 0) {
            wait_value = std::max(wait_value, slot.upload_value);
            continue;
        }
        if (slot.failed.load(std::memory_order_relaxed) || !slot.pending
            || std::find(uploading.begin(), uploading.end(), index) != uploading.end()) {
            continue;
        }
        uploading.push_back(index);
        GpuTextureRecord& record = records.emplace_back();
        record.flags = slot.facts.flags;
        // False when the image could not be placed: it is omitted, counted.
        const auto place = [&](const LoadedImage& image, const VkFormat format, GpuTextureImage& out) {
            if (!image.valid()) {
                return true;
            }
            std::uint32_t page = 0;
            const std::uint32_t page_layer = place_locked(image, format, page);
            if (page_layer == kNoPageLayer) {
                ++counters_.images_omitted;
                return false;
            }
            out.page_layer = page_layer;
            out.animation = animation_locked(image);
            copies.push_back(Copy{page, page_layer >> kPageSlotBits, &image});
            staging_bytes += image_bytes(image);
            return true;
        };
        const bool albedo_omitted = !place(slot.pending->albedo, kColourFormat, record.albedo);
        if (place(slot.pending->normal, kDataFormat, record.normal) && slot.pending->normal.valid()) {
            record.relief_depth = slot.pending->relief_depth;
            GpuTextureImage bounds{};
            if (place(slot.pending->relief_bounds, kDataFormat, bounds)) {
                record.relief_bounds = bounds.page_layer;
            }
        }
        const bool specular_omitted = !place(slot.pending->specular, kDataFormat, record.specular);
        place(slot.pending->emissive, kColourFormat, record.emissive);
        omitted.emplace_back(albedo_omitted, specular_omitted);
    }
    if (uploading.empty()) {
        return wait_value;
    }

    TextureUploads::InFlight flight;
    // The pages this upload writes first (below).
    std::vector<std::uint32_t> first_written;
    try {
        flight.staging = device::create_buffer(uploads_->runtime_, std::max<std::uint64_t>(staging_bytes, 4),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBufferAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate.commandPool = uploads_->command_pool_;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(uploads_->runtime_.device, &allocate, &flight.command_buffer) != VK_SUCCESS) {
            throw std::runtime_error("texture upload command buffer");
        }
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(flight.command_buffer, &begin) != VK_SUCCESS) {
            throw std::runtime_error("texture upload command buffer");
        }

        // A page no submitted upload has written yet goes, whole, from
        // undefined to GENERAL, where it stays (texture_heap.cpp): the layers
        // written later are never in use by a frame, so they need no layout
        // of their own. A page made for an upload that failed is one of these.
        for (const Copy& copy : copies) {
            if (!pages_[copy.page].initialized
                && std::find(first_written.begin(), first_written.end(), copy.page) == first_written.end()) {
                first_written.push_back(copy.page);
            }
        }
        std::vector<VkImageMemoryBarrier> to_general;
        for (const std::uint32_t page : first_written) {
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = pages_[page].image.image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                VK_REMAINING_ARRAY_LAYERS};
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_general.push_back(barrier);
        }
        if (!to_general.empty()) {
            vkCmdPipelineBarrier(flight.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                static_cast<std::uint32_t>(to_general.size()), to_general.data());
        }

        // Each level's layers lie one after another in staging, so one copy
        // per level fills every frame.
        auto* const staging = static_cast<std::uint8_t*>(flight.staging.mapped);
        std::uint64_t cursor = 0;
        std::vector<VkBufferImageCopy> regions;
        for (const Copy& copy : copies) {
            const LoadedImage& image = *copy.image;
            regions.clear();
            for (std::uint32_t level = 0; level < image.layers.front().size(); ++level) {
                VkBufferImageCopy region{};
                region.bufferOffset = cursor;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, copy.first_layer,
                    static_cast<std::uint32_t>(image.layers.size())};
                region.imageExtent = {image.layers.front()[level].width, image.layers.front()[level].height, 1};
                for (const MipChain& layer : image.layers) {
                    const std::vector<std::uint8_t>& texels = layer[level].texels;
                    std::memcpy(staging + cursor, texels.data(), texels.size());
                    cursor += texels.size();
                }
                regions.push_back(region);
            }
            vkCmdCopyBufferToImage(flight.command_buffer, flight.staging.buffer, pages_[copy.page].image.image,
                VK_IMAGE_LAYOUT_GENERAL, static_cast<std::uint32_t>(regions.size()), regions.data());
        }
        // The copies before any shader read; whatever reads the textures
        // waits on this upload's timeline value.
        VkMemoryBarrier written{};
        written.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        written.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(flight.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &written, 0, nullptr, 0, nullptr);

        // The submission ends the command buffer.
        flight.value = ++uploads_->next_value_;
        device::submit_reusable_command_buffer_timeline(
            uploads_->runtime_, flight.command_buffer, uploads_->timeline_, flight.value, "vkQueueSubmit texture upload");
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
        // Nothing was submitted (no staging memory, a failed command buffer):
        // rewind placed layers and animations so the textures stay pending for
        // a later call and read as no image until then.
        if (flight.command_buffer != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(uploads_->runtime_.device, uploads_->command_pool_, 1, &flight.command_buffer);
        }
        device::destroy_buffer(uploads_->runtime_, flight.staging);
        for (std::size_t p = 0; p < pages_.size(); ++p) {
            pages_[p].used = p < saved_page_used.size() ? saved_page_used[p] : 0u;
        }
        animation_words_ = saved_animation_words;
        counters_.failed_uploads += uploading.size();
        return wait_value;
    }
    for (const std::uint32_t page : first_written) {
        pages_[page].initialized = true;
    }
    // Records are written once the upload is submitted: nothing that draws
    // these slots runs before its upload's value.
    for (std::size_t i = 0; i < uploading.size(); ++i) {
        const std::uint32_t index = uploading[i];
        std::memcpy(static_cast<GpuTextureRecord*>(records_.mapped) + index, &records[i], sizeof(GpuTextureRecord));
        Slot& slot = slots_[index];
        if (omitted[i].first) {
            slot.albedo_omitted.store(true, std::memory_order_release);
        }
        if (omitted[i].second) {
            slot.specular_omitted.store(true, std::memory_order_release);
        }
        slot.upload_value = flight.value;
        slot.pending.reset();
    }
    ++counters_.uploads;
    counters_.upload_bytes += staging_bytes;
    last_upload_value_ = flight.value;
    uploads_->in_flight_.push_back(std::move(flight));
    return std::max(wait_value, last_upload_value_);
}

bool TextureStore::resident(const std::uint32_t slot) {
    if (uploads_ == nullptr) {
        return false;
    }
    std::uint64_t value = 0;
    {
        std::lock_guard<std::mutex> lock(uploads_->mutex_);
        if (slot >= kMaxStoreTextures) {
            return false;
        }
        value = slots_[slot].upload_value;
    }
    return value != 0 && uploads_->completed_value() >= value;
}

std::shared_ptr<const TextureTexels> TextureStore::texels(const std::uint32_t slot) {
    if (slot >= kMaxStoreTextures || !slots_[slot].loaded.load(std::memory_order_acquire)
        || slots_[slot].failed.load(std::memory_order_relaxed)) {
        return {};
    }
    Slot& entry = slots_[slot];
    {
        std::lock_guard<std::mutex> lock(texels_mutex_);
        if (entry.texels) {
            return entry.texels;
        }
    }
    auto texels = std::make_shared<TextureTexels>();
    try {
        const auto ctm = ctm_rules_if_read();
        const asset::CtmRule* const repeat_rule =
            slot != kMissingTextureSlot && ctm != nullptr ? ctm->find_repeat_sheet(entry.texture) : nullptr;
        const LoadedTexture loaded = repeat_rule != nullptr
            ? load_ctm_repeat_sheet(*packs_, settings_, *repeat_rule)
            : load_texture(*packs_, settings_,
                  slot == kMissingTextureSlot ? std::string(kMissingTextureId) : asset::texture_id(entry.texture));
        if (!loaded.albedo.valid()) {
            return {};
        }
        // What the GPU record holds: an image its upload omitted is none.
        if (!entry.albedo_omitted.load(std::memory_order_relaxed)) {
            texels->albedo = loaded.albedo.layers.front().front();
        }
        if (!entry.specular_omitted.load(std::memory_order_relaxed)) {
            for (const MipChain& layer : loaded.specular.layers) {
                texels->specular_frames.push_back(layer.front());
            }
        }
    } catch (...) {
        return {};
    }
    std::lock_guard<std::mutex> lock(texels_mutex_);
    if (!entry.texels) {
        entry.texels = std::move(texels);
    }
    return entry.texels;
}

device::TimelineWait upload_texture_batches(
    const std::span<TextureStore* const> stores,
    const std::span<const std::vector<std::uint32_t>* const> slots) {
    device::TimelineWait wait{};
    std::vector<TextureStore*> done;
    std::vector<std::uint32_t> batch;
    for (std::size_t i = 0; i < stores.size() && i < slots.size(); ++i) {
        TextureStore* const store = stores[i];
        if (store == nullptr || std::find(done.begin(), done.end(), store) != done.end()) {
            continue;
        }
        done.push_back(store);
        batch.clear();
        for (std::size_t j = i; j < stores.size() && j < slots.size(); ++j) {
            if (stores[j] == store && slots[j] != nullptr) {
                batch.insert(batch.end(), slots[j]->begin(), slots[j]->end());
            }
        }
        const std::uint64_t value = store->upload(batch);
        if (value != 0) {
            wait.semaphore = store->timeline();
            wait.value = std::max(wait.value, value);
        }
    }
    return wait;
}

std::shared_ptr<const asset::CtmRules> TextureStore::ctm_rules() {
    std::call_once(ctm_once_, [this]() noexcept {
        if (packs_ != nullptr) {
            try {
                ctm_ = asset::CtmRules::load(*packs_);
            } catch (...) {
                // Out of memory reading them: no rules apply (counted).
                ctm_failed_.store(true, std::memory_order_relaxed);
            }
        }
        ctm_read_.store(true, std::memory_order_release);
    });
    return ctm_;
}

std::shared_ptr<const asset::CtmRules> TextureStore::ctm_rules_if_read() const {
    return ctm_read_.load(std::memory_order_acquire) ? ctm_ : nullptr;
}

TextureStoreCounters TextureStore::counters() {
    if (uploads_ == nullptr) {
        std::lock_guard<std::mutex> lock(slots_mutex_);
        return counters_;
    }
    std::scoped_lock lock(slots_mutex_, uploads_->mutex_);
    return counters_;
}

}  // namespace renderer::texture
