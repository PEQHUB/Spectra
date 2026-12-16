#include "world_rt_frame_textures.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../asset/png_image.h"
#include "../asset/resource_pack_stack.h"
#include "../device/gpu_allocator.h"
#include "../diag/thread_cpu.h"
#include "../scene/gpu_hit_data.h"
#include "../scene/world_rt_material_layout.h"

namespace renderer::frame {
namespace {

// Larger files are not decoded: they fail, counted.
constexpr std::uint64_t kMaxTextureTexels = 1024u * 1024u;
// Decoded textures waiting for a frame; also the most one frame uploads.
constexpr std::uint32_t kDecodedSlots = 8;
constexpr std::size_t kIdBytes = 128;

enum class TextureState : std::uint8_t {
    Empty,
    Queued,
    Decoding,
    Decoded,
    Uploading,
    Resident,
    Failed,
};

struct TextureEntry {
    TextureState state = TextureState::Empty;
    std::uint8_t id_length = 0;
    std::uint16_t frame_columns = 1;
    std::uint16_t frame_rows = 1;
    char id[kIdBytes]{};
};

enum class DecodedState : std::uint8_t { Free, Busy, Ready };

// An image's top left frame, packed ARGB, the hit shaders' texel format.
struct Frame {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint32_t> texels;
};

// One decoded texture and its material maps; its texels grow on the decoder
// only and are reused. The decoder alone touches a Busy slot, the frame alone
// a Ready one.
struct Decoded {
    DecodedState state = DecodedState::Free;
    std::uint32_t texture = 0;
    std::uint64_t generation = 0;
    Frame sprite;
    bool normal = false;
    Frame normal_map;
    bool specular = false;
    bool specular_emits = false;
    bool specular_radser2 = false;
    Frame specular_map;
};

std::uint64_t frame_texels(const Frame& frame) noexcept {
    return static_cast<std::uint64_t>(frame.width) * frame.height;
}

std::uint64_t decoded_texels(const Decoded& decoded) noexcept {
    return frame_texels(decoded.sprite)
        + (decoded.normal ? frame_texels(decoded.normal_map) : 0)
        + (decoded.specular ? frame_texels(decoded.specular_map) : 0);
}

// What one upload placed: the planned uploads answer traced() and
// the material-map indices before they are resident.
struct Upload {
    std::uint32_t slot = 0;
    std::uint32_t texture = 0;
    bool normal = false;
    bool specular = false;
    bool specular_emits = false;
};

// One frame-submit slot's upload staging, and the uploads of the frame
// recorded for it until it is submitted or not, with the pool texels they
// took.
struct Slot {
    device::BufferResource staging{};
    std::uint32_t pending_count = 0;
    std::array<std::uint32_t, kDecodedSlots> pending{};
    std::uint64_t pending_generation = 0;
    std::uint64_t pool_cursor_before = 0;
    std::uint64_t pool_cursor_after = 0;
};

// The upload staging: the texels of the frame's uploads, then their sprite
// records and their PBR records.
VkDeviceSize upload_texel_bytes(const bool material_maps) noexcept {
    return kMaxTextureTexels * 4u * (material_maps ? 3u : 1u);
}

VkDeviceSize staging_sprite_records(const bool material_maps) noexcept {
    return upload_texel_bytes(material_maps);
}

VkDeviceSize staging_pbr_records(const bool material_maps) noexcept {
    return staging_sprite_records(material_maps) + kDecodedSlots * sizeof(scene::GpuSpriteRecord);
}

VkDeviceSize staging_bytes(const bool material_maps) noexcept {
    return staging_pbr_records(material_maps)
        + (material_maps ? 2u * kDecodedSlots * sizeof(scene::WorldRtPbrMapRecord) : 0u);
}

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

// A file's PNG and source pack, or its "_n" / "_s" twin:
// "namespace:textures/<path>.png", and
// "namespace:optifine/<path>.png" (a random entity texture's variant,
// OptiFine's optifine/random/); absent for another id.
asset::LocatedAsset file_png(
    const asset::ResourcePackStack& packs, const std::string& id, std::string_view suffix) {
    constexpr std::string_view kSuffix = ".png";
    const std::size_t colon = id.find(':');
    if (colon == std::string::npos) {
        return {};
    }
    const std::string_view path = std::string_view(id).substr(colon + 1);
    if ((!path.starts_with("textures/") && !path.starts_with("optifine/"))
        || !path.ends_with(kSuffix)) {
        return {};
    }
    std::string relative = "assets/";
    relative.append(id, 0, colon);
    relative += '/';
    relative += path.substr(0, path.size() - kSuffix.size());
    relative += suffix;
    relative += kSuffix;
    return packs.locate_asset(relative);
}

// The top left frame of `columns` x `rows` of a PNG, or false.
bool decode_frame(
    const std::vector<std::uint8_t>& bytes,
    const std::uint32_t columns,
    const std::uint32_t rows,
    Frame& out) noexcept {
    try {
        const asset::PngImage image = asset::load_png_rgba_from_memory(bytes.data(), bytes.size());
        if (!image.valid() || columns == 0 || rows == 0
            || static_cast<std::uint32_t>(image.width) % columns != 0
            || static_cast<std::uint32_t>(image.height) % rows != 0) {
            return false;
        }
        const std::uint32_t width = static_cast<std::uint32_t>(image.width) / columns;
        const std::uint32_t height = static_cast<std::uint32_t>(image.height) / rows;
        if (width == 0 || height == 0 || static_cast<std::uint64_t>(width) * height > kMaxTextureTexels) {
            return false;
        }
        out.texels.resize(static_cast<std::size_t>(width) * height);
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                const std::uint8_t* rgba = image.rgba.data()
                    + (static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) + x) * 4u;
                out.texels[static_cast<std::size_t>(y) * width + x] = (static_cast<std::uint32_t>(rgba[3]) << 24)
                    | (static_cast<std::uint32_t>(rgba[0]) << 16)
                    | (static_cast<std::uint32_t>(rgba[1]) << 8)
                    | static_cast<std::uint32_t>(rgba[2]);
            }
        }
        out.width = width;
        out.height = height;
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

struct WorldRtFrameTextures::State {
    explicit State(const WorldRtFrameTextureConfig& config_in)
        : config(config_in),
          entries(config_in.capacity),
          queue(config_in.capacity),
          resident(config_in.capacity, false),
          normal(config_in.capacity, false),
          specular(config_in.capacity, false),
          specular_emits(config_in.capacity, false) {}

    // At process exit without teardown, Windows has already ended the
    // decoder; a joinable std::thread would terminate the process here.
    ~State() {
        if (decoder.joinable()) {
            decoder.detach();
        }
    }

    WorldRtFrameTextureConfig config;

    // The registry, the decode queue and the decoded slots, under `mutex`.
    std::mutex mutex;
    std::condition_variable wake;
    std::shared_ptr<const asset::ResourcePackStack> stack;
    std::uint64_t generation = 0;
    std::vector<TextureEntry> entries;
    // Each index is queued at most once at a time, so this never overflows.
    std::vector<std::uint32_t> queue;
    std::uint32_t queue_head = 0;
    std::uint32_t queue_count = 0;
    std::array<Decoded, kDecodedSlots> decoded{};
    std::uint32_t failed = 0;
    std::uint32_t conflicts = 0;
    bool stopping = false;
    std::thread decoder;

    // Below: the frame thread's, under the renderer's lock.
    device::GpuRuntimeContext runtime{};
    std::vector<Slot> slots;
    device::BufferResource pool{};
    VkDeviceAddress pool_address = 0;
    std::uint64_t pool_cursor = 0;
    std::vector<bool> resident;
    std::vector<bool> normal;
    std::vector<bool> specular;
    std::vector<bool> specular_emits;
    std::uint32_t resident_count = 0;
    std::uint32_t upload_count = 0;
    std::array<Upload, kDecodedSlots> uploads{};

    VkDeviceSize sprite_record_bytes() const noexcept {
        return static_cast<VkDeviceSize>(config.capacity) * sizeof(scene::GpuSpriteRecord);
    }
    VkDeviceSize pbr_record_bytes() const noexcept {
        return config.material_maps
            ? 2u * static_cast<VkDeviceSize>(config.capacity) * sizeof(scene::WorldRtPbrMapRecord)
            : 0u;
    }
    VkDeviceSize pixels_offset() const noexcept {
        return sprite_record_bytes() + pbr_record_bytes();
    }

    // Lock held.
    bool enqueue(const std::uint32_t index) noexcept {
        if (queue_count == queue.size()) {
            entries[index].state = TextureState::Failed;
            ++failed;
            return false;
        }
        queue[(queue_head + queue_count) % config.capacity] = index;
        ++queue_count;
        entries[index].state = TextureState::Queued;
        return true;
    }

    std::uint32_t free_decoded_slot() const noexcept {
        for (std::uint32_t slot = 0; slot < kDecodedSlots; ++slot) {
            if (decoded[slot].state == DecodedState::Free) {
                return slot;
            }
        }
        return kDecodedSlots;
    }

    // Reads and decodes one texture and its material maps, without the lock.
    bool decode(const asset::ResourcePackStack& packs, const std::string& id,
            const std::uint32_t columns, const std::uint32_t rows, Decoded& out) const noexcept {
        try {
            const asset::LocatedAsset sprite = file_png(packs, id, "");
            if (sprite.bytes == nullptr || sprite.bytes->empty()
                || !decode_frame(*sprite.bytes, columns, rows, out.sprite)) {
                return false;
            }
            out.normal = false;
            out.specular = false;
            out.specular_emits = false;
            out.specular_radser2 = false;
            if (config.material_maps) {
                // LabPBR's RG are DirectX tangent normals, B is AO, and A is
                // height (including 0); preserve all bytes without gamma.
                // https://shaderlabs.org/wiki/LabPBR_Material_Standard
                const asset::LocatedAsset normal = file_png(packs, id, "_n");
                if (normal.bytes != nullptr && normal.pack_rank >= sprite.pack_rank
                    && !normal.bytes->empty() && decode_frame(*normal.bytes, columns, rows, out.normal_map)) {
                    out.normal = true;
                    for (std::uint32_t& texel : out.normal_map.texels) {
                        // Clear albedo can leave RG=(0,0), which cannot
                        // encode a unit normal; match the texture store's
                        // flat-normal treatment without changing AO/height.
                        if ((texel & 0x00FFFF00u) == 0) {
                            texel |= 0x00808000u;
                        }
                    }
                }
                // LabPBR pairs a texture with "<path>_s.png", laid out as
                // the texture is, animation frames and all.
                const asset::LocatedAsset map = file_png(packs, id, "_s");
                if (map.bytes != nullptr && map.pack_rank >= sprite.pack_rank
                    && !map.bytes->empty() && decode_frame(*map.bytes, columns, rows, out.specular_map)) {
                    out.specular = true;
                    for (const std::uint32_t texel : out.specular_map.texels) {
                        const std::uint32_t code = texel >> 24;
                        out.specular_emits = out.specular_emits || (code > 0 && code < 255);
                    }
                    out.specular_radser2 = map.radser2_materials;
                }
            }
            return decoded_texels(out) * 4u <= upload_texel_bytes(config.material_maps);
        } catch (...) {
            return false;
        }
    }

    void decode_loop() {
        std::unique_lock lock(mutex);
        for (;;) {
            std::uint32_t slot = kDecodedSlots;
            wake.wait(lock, [&] {
                if (stopping) {
                    return true;
                }
                if (queue_count == 0 || stack == nullptr) {
                    return false;
                }
                slot = free_decoded_slot();
                return slot != kDecodedSlots;
            });
            if (stopping) {
                return;
            }
            const std::uint32_t index = queue[queue_head];
            queue_head = (queue_head + 1) % config.capacity;
            --queue_count;
            TextureEntry& entry = entries[index];
            if (entry.state != TextureState::Queued) {
                continue;
            }
            entry.state = TextureState::Decoding;
            Decoded& out = decoded[slot];
            out.state = DecodedState::Busy;
            out.texture = index;
            out.generation = generation;
            std::shared_ptr<const asset::ResourcePackStack> packs = stack;
            const std::uint32_t columns = entry.frame_columns;
            const std::uint32_t rows = entry.frame_rows;
            std::string id;
            try {
                id.assign(entry.id, entry.id_length);
            } catch (...) {
                // No memory for the id: the texture fails below.
            }
            // The lock is held only for this bookkeeping: never while a
            // texture is read and decoded, nor while the last reference to
            // an older generation's packs is dropped, so a frame never waits
            // on a decode.
            lock.unlock();
            const bool ok = !id.empty() && decode(*packs, id, columns, rows, out);
            packs.reset();
            lock.lock();
            if (out.generation != generation || entries[index].state != TextureState::Decoding) {
                // The resource generation moved on while it decoded.
                out.state = DecodedState::Free;
                continue;
            }
            if (ok) {
                out.state = DecodedState::Ready;
                entries[index].state = TextureState::Decoded;
            } else {
                out.state = DecodedState::Free;
                entries[index].state = TextureState::Failed;
                ++failed;
            }
        }
    }

    void ensure_decoder() noexcept {
        if (decoder.joinable()) {
            return;
        }
        try {
            {
                const std::scoped_lock lock(mutex);
                stopping = false;
            }
            decoder = std::thread([this] { decode_loop(); });
            diag::name_thread(decoder, config.decoder_name);
        } catch (...) {
            // No thread: registered textures stay queued and untraced.
        }
    }

    void stop_decoder() {
        {
            const std::scoped_lock lock(mutex);
            stopping = true;
        }
        wake.notify_all();
        if (decoder.joinable()) {
            decoder.join();
        }
    }

    // The slot's frame will not run its uploads: those textures decode
    // again, and their pool texels return when nothing was placed after them.
    void release(Slot& slot) noexcept {
        if (slot.pending_count == 0) {
            return;
        }
        bool queued = false;
        {
            const std::scoped_lock lock(mutex);
            if (slot.pending_generation == generation) {
                for (std::uint32_t upload = 0; upload < slot.pending_count; ++upload) {
                    const std::uint32_t texture = slot.pending[upload];
                    if (entries[texture].state == TextureState::Uploading) {
                        queued = enqueue(texture) || queued;
                    }
                }
            }
        }
        if (pool_cursor == slot.pool_cursor_after) {
            pool_cursor = slot.pool_cursor_before;
        }
        slot.pending_count = 0;
        if (queued) {
            wake.notify_one();
        }
    }

    const Upload* planned(const std::uint32_t texture) const noexcept {
        for (std::uint32_t upload = 0; upload < upload_count; ++upload) {
            if (uploads[upload].texture == texture) {
                return &uploads[upload];
            }
        }
        return nullptr;
    }
};

WorldRtFrameTextures::WorldRtFrameTextures(const WorldRtFrameTextureConfig& config)
    : state_(std::make_unique<State>(config)) {}

WorldRtFrameTextures::~WorldRtFrameTextures() = default;

bool WorldRtFrameTextures::register_textures(
    const std::uint64_t generation,
    const std::span<const WorldRtFrameTextureEntry> entries) noexcept {
    State& s = *state_;
    bool queued = false;
    {
        const std::scoped_lock lock(s.mutex);
        if (generation == 0 || generation != s.generation) {
            return false;
        }
        for (const WorldRtFrameTextureEntry& texture : entries) {
            if (texture.index >= s.config.capacity || texture.id_length == 0 || texture.id_length > kIdBytes) {
                continue;
            }
            TextureEntry& entry = s.entries[texture.index];
            if (entry.state != TextureState::Empty) {
                if (entry.id_length != texture.id_length
                    || std::memcmp(entry.id, texture.id, texture.id_length) != 0
                    || entry.frame_columns != texture.frame_columns
                    || entry.frame_rows != texture.frame_rows) {
                    ++s.conflicts;
                }
                continue;
            }
            std::memcpy(entry.id, texture.id, texture.id_length);
            entry.id_length = static_cast<std::uint8_t>(texture.id_length);
            entry.frame_columns = std::max<std::uint16_t>(texture.frame_columns, 1);
            entry.frame_rows = std::max<std::uint16_t>(texture.frame_rows, 1);
            queued = s.enqueue(texture.index) || queued;
        }
    }
    if (queued) {
        s.wake.notify_one();
    }
    return true;
}

void WorldRtFrameTextures::set_resources(
    std::shared_ptr<const asset::ResourcePackStack> stack,
    const std::uint64_t generation) noexcept {
    State& s = *state_;
    bool forget = false;
    {
        const std::scoped_lock lock(s.mutex);
        // The packs it held are freed after the lock, not under it.
        s.stack.swap(stack);
        if (generation != s.generation) {
            s.generation = generation;
            forget = true;
            std::fill(s.entries.begin(), s.entries.end(), TextureEntry{});
            s.queue_head = 0;
            s.queue_count = 0;
            for (Decoded& decoded : s.decoded) {
                if (decoded.state == DecodedState::Ready) {
                    decoded.state = DecodedState::Free;
                }
            }
            s.failed = 0;
            s.conflicts = 0;
        }
    }
    if (forget) {
        // Frames still in flight read the pool; the next upload's barrier
        // waits for them before it overwrites anything.
        std::fill(s.resident.begin(), s.resident.end(), false);
        std::fill(s.normal.begin(), s.normal.end(), false);
        std::fill(s.specular.begin(), s.specular.end(), false);
        std::fill(s.specular_emits.begin(), s.specular_emits.end(), false);
        s.resident_count = 0;
        s.pool_cursor = 0;
        s.upload_count = 0;
        for (Slot& slot : s.slots) {
            slot.pending_count = 0;
        }
    }
    s.ensure_decoder();
    s.wake.notify_one();
}

std::uint64_t WorldRtFrameTextures::generation() const noexcept {
    return state_->generation;
}

void WorldRtFrameTextures::configure(device::GpuRuntimeContext runtime, const std::size_t slot_count) {
    State& s = *state_;
    s.runtime = runtime;
    for (Slot& slot : s.slots) {
        device::destroy_buffer(runtime, slot.staging);
    }
    s.slots.clear();
    s.slots.resize(slot_count);
    try {
        if (s.pool.buffer == VK_NULL_HANDLE) {
            s.pool = device::create_buffer(
                runtime,
                s.pixels_offset() + s.config.pool_texels * 4u,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                device::GpuMemoryPool::general,
                16);
            s.pool_address = device::buffer_address(runtime, s.pool);
        }
        for (Slot& slot : s.slots) {
            slot.staging = device::create_buffer(
                runtime,
                staging_bytes(s.config.material_maps),
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                device::GpuMemoryPool::general,
                16);
            if (slot.staging.mapped == nullptr) {
                throw std::runtime_error("world-rt-frame-texture-staging-not-mapped");
            }
        }
    } catch (const device::VulkanDeviceLostError&) {
        throw;
    } catch (...) {
        // No pool or staging: no texture uploads until the renderer is
        // recreated, so no quad of this kind is traced. Allocation is never
        // retried by a frame.
        for (Slot& slot : s.slots) {
            device::destroy_buffer(runtime, slot.staging);
        }
        device::destroy_buffer(runtime, s.pool);
        s.pool_address = 0;
    }
    s.ensure_decoder();
}

void WorldRtFrameTextures::plan_uploads() noexcept {
    State& s = *state_;
    s.upload_count = 0;
    if (s.pool_address == 0) {
        return;
    }
    bool freed = false;
    {
        const std::scoped_lock lock(s.mutex);
        VkDeviceSize bytes = 0;
        std::uint64_t cursor = s.pool_cursor;
        for (std::uint32_t slot = 0; slot < kDecodedSlots; ++slot) {
            Decoded& decoded = s.decoded[slot];
            if (decoded.state != DecodedState::Ready) {
                continue;
            }
            const std::uint64_t texels = decoded_texels(decoded);
            if (decoded.generation != s.generation || cursor + texels > s.config.pool_texels) {
                if (decoded.generation == s.generation) {
                    s.entries[decoded.texture].state = TextureState::Failed;
                    ++s.failed;
                }
                decoded.state = DecodedState::Free;
                freed = true;
                continue;
            }
            if (bytes + texels * 4u > upload_texel_bytes(s.config.material_maps)) {
                continue;
            }
            s.uploads[s.upload_count++] = Upload{
                slot, decoded.texture, decoded.normal, decoded.specular, decoded.specular_emits};
            bytes += texels * 4u;
            cursor += texels;
        }
    }
    if (freed) {
        s.wake.notify_one();
    }
}

bool WorldRtFrameTextures::traced(const std::uint32_t texture) const noexcept {
    const State& s = *state_;
    return texture < s.config.capacity && (s.resident[texture] || s.planned(texture) != nullptr);
}

std::int32_t WorldRtFrameTextures::normal_map_index(const std::uint32_t texture) const noexcept {
    const State& s = *state_;
    if (texture >= s.config.capacity) {
        return -1;
    }
    if (s.resident[texture]) {
        return s.normal[texture] ? static_cast<std::int32_t>(2u * texture) : -1;
    }
    const Upload* upload = s.planned(texture);
    return upload != nullptr && upload->normal ? static_cast<std::int32_t>(2u * texture) : -1;
}

std::int32_t WorldRtFrameTextures::specular_map_index(const std::uint32_t texture) const noexcept {
    const State& s = *state_;
    if (texture >= s.config.capacity) {
        return -1;
    }
    if (s.resident[texture]) {
        return s.specular[texture] ? static_cast<std::int32_t>(2u * texture + 1u) : -1;
    }
    const Upload* upload = s.planned(texture);
    return upload != nullptr && upload->specular ? static_cast<std::int32_t>(2u * texture + 1u) : -1;
}

bool WorldRtFrameTextures::specular_emits(const std::uint32_t texture) const noexcept {
    const State& s = *state_;
    if (texture >= s.config.capacity) {
        return false;
    }
    if (s.resident[texture]) {
        return s.specular_emits[texture];
    }
    const Upload* upload = s.planned(texture);
    return upload != nullptr && upload->specular_emits;
}

void WorldRtFrameTextures::record(const std::uint32_t slot_index, const VkCommandBuffer cmd) {
    State& s = *state_;
    if (slot_index >= s.slots.size() || cmd == VK_NULL_HANDLE) {
        return;
    }
    Slot& slot = s.slots[slot_index];
    // An earlier frame of this slot that was neither submitted nor aborted.
    s.release(slot);
    if (s.upload_count == 0 || s.pool_address == 0 || slot.staging.mapped == nullptr) {
        s.upload_count = 0;
        return;
    }
    auto* const staging = static_cast<std::uint8_t*>(slot.staging.mapped);
    const bool maps = s.config.material_maps;
    // Texels into the pool after those placed before, the sprite record at
    // the texture's index and its material records at 2*index and 2*index+1.
    std::array<VkBufferCopy, 6 * kDecodedSlots> copies{};
    std::uint32_t copy_count = 0;
    {
        const std::scoped_lock lock(s.mutex);
        slot.pool_cursor_before = s.pool_cursor;
        VkDeviceSize upload_offset = 0;
        for (std::uint32_t upload = 0; upload < s.upload_count; ++upload) {
            Decoded& decoded = s.decoded[s.uploads[upload].slot];
            if (decoded.state != DecodedState::Ready || decoded.texture != s.uploads[upload].texture) {
                continue;
            }
            const auto place = [&](const Frame& frame) {
                const std::uint64_t texels = frame_texels(frame);
                const std::int32_t offset = static_cast<std::int32_t>(s.pool_cursor);
                std::memcpy(staging + upload_offset, frame.texels.data(), texels * 4u);
                copies[copy_count++] = VkBufferCopy{
                    upload_offset, s.pixels_offset() + s.pool_cursor * 4u, texels * 4u};
                upload_offset += texels * 4u;
                s.pool_cursor += texels;
                return offset;
            };
            const scene::GpuSpriteRecord sprite{
                place(decoded.sprite),
                static_cast<std::int32_t>(decoded.sprite.width),
                static_cast<std::int32_t>(decoded.sprite.height),
                0};
            const VkDeviceSize sprite_at = staging_sprite_records(maps) + upload * sizeof(sprite);
            std::memcpy(staging + sprite_at, &sprite, sizeof(sprite));
            copies[copy_count++] = VkBufferCopy{
                sprite_at, static_cast<VkDeviceSize>(decoded.texture) * sizeof(sprite), sizeof(sprite)};
            if (maps) {
                const auto place_map = [&](const Frame& image, const bool valid, const std::uint32_t kind,
                                           const std::int32_t flags) {
                    scene::WorldRtPbrMapRecord map{};
                    if (valid) {
                        map.pixel_offset = place(image);
                        map.width = static_cast<std::int32_t>(image.width);
                        map.height = static_cast<std::int32_t>(image.height);
                        map.source_width = map.width;
                        map.source_height = map.height;
                        map.frame_count = 1;
                        map.flags = scene::kWorldRtPbrMapFlagValid | flags;
                    }
                    const VkDeviceSize map_at = staging_pbr_records(maps)
                        + (2u * upload + kind) * sizeof(map);
                    std::memcpy(staging + map_at, &map, sizeof(map));
                    copies[copy_count++] = VkBufferCopy{
                        map_at,
                        s.sprite_record_bytes()
                            + (2u * static_cast<VkDeviceSize>(decoded.texture) + kind) * sizeof(map),
                        sizeof(map)};
                };
                place_map(decoded.normal_map, decoded.normal, 0, 0);
                place_map(decoded.specular_map, decoded.specular, 1,
                    decoded.specular_radser2 ? scene::kWorldRtPbrMapFlagRadser2Materials : 0);
            }
            s.entries[decoded.texture].state = TextureState::Uploading;
            decoded.state = DecodedState::Free;
            slot.pending[slot.pending_count++] = decoded.texture;
        }
        slot.pending_generation = s.generation;
        slot.pool_cursor_after = s.pool_cursor;
    }
    s.wake.notify_one();
    if (copy_count == 0) {
        return;
    }
    // Earlier frames' traces may still read the pool: the copies wait for
    // them, and the traces that follow for the copies.
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 0, nullptr);
    vkCmdCopyBuffer(cmd, slot.staging.buffer, s.pool.buffer, copy_count, copies.data());
    VkMemoryBarrier copied{};
    copied.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copied.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    copied.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        0, 1, &copied, 0, nullptr, 0, nullptr);
}

void WorldRtFrameTextures::commit(const std::uint32_t slot_index) noexcept {
    State& s = *state_;
    if (slot_index >= s.slots.size()) {
        return;
    }
    Slot& slot = s.slots[slot_index];
    if (slot.pending_count == 0) {
        return;
    }
    {
        const std::scoped_lock lock(s.mutex);
        if (slot.pending_generation == s.generation) {
            for (std::uint32_t upload = 0; upload < slot.pending_count; ++upload) {
                const std::uint32_t texture = slot.pending[upload];
                if (s.entries[texture].state != TextureState::Uploading) {
                    continue;
                }
                s.entries[texture].state = TextureState::Resident;
                if (!s.resident[texture]) {
                    s.resident[texture] = true;
                    ++s.resident_count;
                }
            }
        }
    }
    // What each upload brought, as planned for its frame.
    for (std::uint32_t upload = 0; upload < s.upload_count; ++upload) {
        const Upload& planned = s.uploads[upload];
        if (s.resident[planned.texture]) {
            s.normal[planned.texture] = planned.normal;
            s.specular[planned.texture] = planned.specular;
            s.specular_emits[planned.texture] = planned.specular_emits;
        }
    }
    slot.pending_count = 0;
}

void WorldRtFrameTextures::abort(const std::uint32_t slot_index) noexcept {
    State& s = *state_;
    if (slot_index < s.slots.size()) {
        s.release(s.slots[slot_index]);
    }
}

void WorldRtFrameTextures::destroy(device::GpuRuntimeContext runtime) {
    State& s = *state_;
    s.stop_decoder();
    for (Slot& slot : s.slots) {
        device::destroy_buffer(runtime, slot.staging);
    }
    s.slots.clear();
    device::destroy_buffer(runtime, s.pool);
    s.pool_address = 0;
    s.pool_cursor = 0;
    std::fill(s.resident.begin(), s.resident.end(), false);
    std::fill(s.normal.begin(), s.normal.end(), false);
    std::fill(s.specular.begin(), s.specular.end(), false);
    std::fill(s.specular_emits.begin(), s.specular_emits.end(), false);
    s.resident_count = 0;
    s.upload_count = 0;
    // What was registered stays registered and decodes again.
    const std::scoped_lock lock(s.mutex);
    s.queue_head = 0;
    s.queue_count = 0;
    for (Decoded& decoded : s.decoded) {
        decoded.state = DecodedState::Free;
    }
    for (std::uint32_t index = 0; index < s.config.capacity; ++index) {
        const TextureState texture_state = s.entries[index].state;
        if (texture_state != TextureState::Empty && texture_state != TextureState::Failed) {
            s.enqueue(index);
        }
    }
    s.stopping = false;
}

WorldRtFrameTexturePool WorldRtFrameTextures::pool() const noexcept {
    const State& s = *state_;
    WorldRtFrameTexturePool pool{};
    if (s.pool_address == 0) {
        return pool;
    }
    pool.sprite_records = s.pool_address;
    pool.sprite_record_count = static_cast<std::int32_t>(s.config.capacity);
    pool.sprite_pixels = s.pool_address + s.pixels_offset();
    pool.sprite_pixel_count = static_cast<std::int32_t>(s.config.pool_texels);
    if (s.config.material_maps) {
        pool.pbr_records = s.pool_address + s.sprite_record_bytes();
        pool.pbr_record_count = static_cast<std::int32_t>(2u * s.config.capacity);
    }
    return pool;
}

WorldRtFrameTextureCounters WorldRtFrameTextures::counters() const noexcept {
    State& s = *state_;
    WorldRtFrameTextureCounters counters{};
    counters.resident = s.resident_count;
    const std::scoped_lock lock(s.mutex);
    counters.failed = s.failed;
    counters.conflicts = s.conflicts;
    return counters;
}

}  // namespace renderer::frame
