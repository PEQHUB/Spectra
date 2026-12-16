// DXGI flip-model presentation; see dxgi_presenter.h.
//
// Per frame:
//   Minecraft's submit (Vulkan): wait copyDone >= the ring slot's last copy,
//     acquire the slot from VK_QUEUE_FAMILY_EXTERNAL, draw, release it back,
//     signal vkDone = n.
//   dxgi_present (D3D12 direct queue): Wait(vkDone, n), back buffer
//     PRESENT -> COPY_DEST, CopyResource, COPY_DEST -> PRESENT,
//     Signal(copyDone, m), Present.
// Both are D3D12 fences shared as NT handles and imported into Vulkan as
// timeline semaphores, so neither CPU waits for the other API.
//
// With NVIDIA Streamline (streamline.h) the D3D12 device, the factory and the
// queue are upgraded to Streamline's proxies and the swapchain is made through
// them (manual hooking, ProgrammingGuideManualHooking.md §4.1); every other
// call goes to the base interfaces. Reflex paces the frame before Minecraft
// polls input. DLSS Frame Generation reads four more shared images per slot,
// drawn and copied beside the frame in Minecraft's submit: the HUD-less colour,
// the UI alpha, the depth and the motion. copyDone is signalled after Present,
// which Streamline holds the queue behind until frame generation has read
// them (sl_dlss_g.h, DLSSGQueueParallelismMode::eBlockPresentingClientQueue),
// so it still gates every reuse of a slot.
//
// Sources (learn.microsoft.com/windows/win32/..., docs.vulkan.org/refpages):
// - direct3ddxgi/for-best-performance--use-dxgi-flip-model: the GPU stalls on
//   the first write to a back buffer until it is available.
// - api/dxgi1_2/nf-dxgi1_2-idxgifactory2-createswapchainforhwnd: for D3D12,
//   pDevice is a direct command queue.
// - direct3ddxgi/dxgi-present: ALLOW_TEARING needs the swapchain flag and
//   sync interval 0. api/dxgi/ne-dxgi-dxgi_swap_chain_flag: ResizeBuffers
//   cannot add or remove it. api/dxgi/nf-dxgi-idxgiswapchain-resizebuffers:
//   command lists that used a back buffer are references that block it.
// - direct3d12/using-resource-barriers-to-synchronize-resource-states-in-direct3d-12:
//   back buffers start in COMMON (== PRESENT); a non-simultaneous-access
//   texture is promoted COMMON -> COPY_SOURCE and decays back after
//   ExecuteCommandLists.
// - VkPhysicalDeviceIDProperties: deviceLUID casts to the adapter's LUID.
// - VkImportMemoryWin32HandleInfoKHR, VkMemoryAllocateInfo: importing does not
//   own the NT handle; memoryTypeIndex comes from
//   vkGetMemoryWin32HandlePropertiesKHR.
// - VkD3D12FenceSubmitInfoKHR: import D3D12 fences as timeline semaphores.
// - Vulkan synchronization chapter: resources shared with external APIs need
//   ownership transfers to and from VK_QUEUE_FAMILY_EXTERNAL.

#include "dxgi_presenter.h"

#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <vulkan/vulkan_win32.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

#include "../device/shared_device.h"
#include "present_context.h"
#include "world_rt_spv.hpp"

namespace renderer::present {
namespace {

using Microsoft::WRL::ComPtr;

// Shared images PresentPS draws into; also D3D12 command allocators and
// timestamp pairs, one per copy in flight.
constexpr std::uint32_t kRingSize = 3;
constexpr UINT kBackBufferCount = 3;
// A frame waits on the latency object before it polls input, updates and
// extracts. With one queued present the CPU therefore waited for the whole
// previous frame and the GPU then idled through the update; two let the CPU
// build frame n+1 while the GPU traces frame n.
constexpr UINT kMaxFrameLatency = 2;
// Capture uses D3D12 COPY_SOURCE; Vulkan only renders to the imported ring.
constexpr VkImageUsageFlags kRingUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
// DLSS Frame Generation's depth and motion are copied in; Streamline reads
// all four of its inputs through D3D12 shader resource views.
constexpr VkImageUsageFlags kCopyUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr DXGI_FORMAT kUiAlphaFormat = DXGI_FORMAT_R8_UNORM;
constexpr VkFormat kUiAlphaVkFormat = VK_FORMAT_R8_UNORM;
constexpr DXGI_FORMAT kDepthFormat = DXGI_FORMAT_R32_FLOAT;
constexpr VkFormat kDepthVkFormat = VK_FORMAT_R32_SFLOAT;
constexpr DXGI_FORMAT kMotionFormat = DXGI_FORMAT_R16G16_FLOAT;
constexpr VkFormat kMotionVkFormat = VK_FORMAT_R16G16_SFLOAT;
constexpr DWORD kFrameWaitMs = 100;  // allocator still busy: skip the frame
constexpr DWORD kLatencyWaitMs = 100;
// Values per drained display entry (dxgi_drain_display_nanos).
constexpr std::size_t kDisplayValues = 5;
// Timestamps per copy in flight: the copy's begin and end, and the end of the
// frame generation Streamline ran in its Present (present()).
constexpr UINT kTimestampsPerCopy = 3;
constexpr DWORD kIdleWaitMs = 2000;  // resize and stop
constexpr std::uint64_t kIdleWaitNs = 2'000'000'000ull;

// A D3D12 committed texture imported into Vulkan (create_shared_image).
struct SharedImage {
    ComPtr<ID3D12Resource> texture;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct RingImage {
    SharedImage colour;
    // DLSS Frame Generation's inputs for the frame drawn into this slot, at
    // the swapchain size; the frame's depth and motion fill the render-sized
    // corner (FG §5.2 tags take that extent). Null without frame generation.
    SharedImage hudless;
    SharedImage ui_alpha;
    SharedImage depth;
    SharedImage motion;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkImageView source_view = VK_NULL_HANDLE;
    VkImageView world_view = VK_NULL_HANDLE;  // the composite's HUD-less target in `set`
    std::uint64_t draw_value = 0;
    bool time_pending = false;
    std::uint64_t release_value = 0;  // copyDone of the last copy that read it
    // The last draw into the slot has frame generation inputs, for `camera`
    // and the render extent.
    bool frame_generation = false;
    streamline::Camera camera{};
    VkExtent2D render{};
};

// The composite's second target (dxgi_hudless_target): Vulkan only.
struct WorldTarget {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
};

VkWriteDescriptorSet sampled_write(VkDescriptorSet set, std::uint32_t binding, const VkDescriptorImageInfo& image) {
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &image;
    return write;
}

class Presenter {
public:
    std::string error;
    std::string summary;
    bool failed = false;
    void fail() noexcept { failed = true; ++stats_.skips; }

    bool start(HWND hwnd, std::uint32_t queue_family, std::uint32_t width, std::uint32_t height,
        DxgiPresentMode mode) {
        hwnd_ = hwnd;
        queue_family_ = queue_family;
        mode_ = mode;
        width_ = width;
        height_ = height;
        return open_vulkan() && open_d3d12() && create_present_pipeline()
            && load_frame_generation() && open_swapchain(hwnd);
    }

    bool needs_configure() {
        const bool needed = !failed && (MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST) != monitor_
            || GetWindowLongPtrW(hwnd_, GWL_STYLE) != window_style_ || !factory_->IsCurrent()
            || frame_generation_requested() != frame_generation_ || world_target_stale_);
        // FG §12.0: the swapchain changes only after a present without frame
        // generation, so Streamline's pacer is not presenting meanwhile.
        return needed && !defer_window_change();
    }

    // FG §12.0: while the last present still generated frames, the window
    // or swapchain change waits a frame, which presents with generation off.
    // A refused Off would wait forever: after a few frames the presenter
    // fails instead, and Minecraft falls back to its own swapchain before
    // the change is made.
    bool defer_window_change() {
        // A failed presenter made for frame generation may still present on
        // Streamline's pacer until dxgi_stop drains it: changes wait for that.
        if (failed) return frame_generation_;
        if (!streamline::generated_last_present()) {
            deferrals_ = 0;
            return false;
        }
        if (++deferrals_ > kMaxDeferrals) {
            fail();
            if (error.empty()) error = "frame generation could not be turned off";
            return true;
        }
        streamline::suspend_frame_generation();
        return true;
    }

    // FG §18.0: the setting decides whether the swapchain is made with frame
    // generation loaded; Off unloads it, which removes its copy and queue.
    bool frame_generation_requested() const {
        return streamline_ && !generation_refused_ && streamline::support().frame_generation
            && streamline::requested().frame_generation != streamline::FrameGenerationMode::off;
    }

    bool frame_generation_wanted() const { return !failed && frame_generation_; }

    void begin_frame(pacer::Ticks ticks) {
        // Wait before the final input poll. The Vulkan predictor sees the
        // path trace that Reflex on the DXGI queue cannot time. During
        // generation, Present already regulates output. Only spend the
        // remaining slack before the next real trace (frame_pacer.cpp).
        const bool paced = streamline::low_latency_requested() && pacer::can_pace();
        if (!frame_generation_ && !paced) wait_frame_latency();
        frame_begun_ = true;
        pacer::begin_frame(paced, ticks, streamline::frames_generated());
        streamline::begin_frame();
    }

    // Where Minecraft acquires its image: a frame of its loop began already;
    // one it renders outside the loop (as while a world loads) waits here.
    bool wait_frame_latency_at_acquire() {
        return frame_begun_ || (!frame_generation_ && wait_frame_latency());
    }

    void set_gameplay(bool gameplay) { gameplay_ = gameplay; }

    void set_frame_source(const DxgiFrameSource* source) {
        source_valid_ = source != nullptr && source->depth != VK_NULL_HANDLE && source->motion != VK_NULL_HANDLE
            && source->render.width != 0 && source->render.height != 0;
        if (source_valid_) source_ = *source;
    }

    // The composite's HUD-less target. A new size or format is made by the
    // next configure, which drains both queues before the old one goes.
    DxgiHudlessTarget hudless_target(std::uint32_t width, std::uint32_t height, VkFormat format,
        DxgiCompositeWait wait, std::uint64_t composite_value) {
        if (failed || !frame_generation_ || width == 0 || height == 0 || wait == nullptr) return {};
        if (world_.image == VK_NULL_HANDLE && !create_world_target(width, height, format)) {
            release_world_target();  // never written: nothing to wait for
            return {};
        }
        if (world_.width != width || world_.height != height || world_.format != format) {
            world_target_stale_ = true;
            return {};
        }
        world_wait_ = wait;
        world_written_ = composite_value;
        return {world_.image, world_.view};
    }

    void output_info(double* values) const {
        values[0] = hdr_ ? 1.0 : 0.0;
        values[1] = hdr_ ? DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        values[2] = display_max_nits_;
        values[3] = hdr_ ? peak_ : 1.0;
        values[4] = composition_;
    }

    void set_peak(float peak) noexcept { if (hdr_) peak_ = peak; }

    // The reusable mode transaction. No draw can interleave on the render
    // thread. An HDR candidate is never published until import AND colour
    // space succeed; any candidate failure retries the entire transaction SDR.
    bool configure(std::uint32_t width, std::uint32_t height, DxgiPresentMode mode, bool requested_hdr, float peak_nits) {
        if (failed) return false;
        // FG §12.0, §17.0: the change comes only after a present without
        // frame generation (dxgi_defer_window_change, which FlipGpuSurface
        // asks first); off for the presents after it.
        if (streamline::generated_last_present()) {
            failed = true;
            if (error.empty()) error = "reconfigure: frame generation still on";
            return false;
        }
        streamline::suspend_frame_generation();
        DXGI_OUTPUT_DESC1 output{};
        bool hdr = requested_hdr;
        const bool output_known = read_output(output);
        display_max_nits_ = output_known && std::isfinite(output.MaxLuminance) ? output.MaxLuminance : 0.0f;
        // The override and Automatic use the same measured-nits/203 contract.
        // ST2084 is bounded at 10,000 nits (output_modes.hlsl, ITU-R BT.2100).
        const float nits = peak_nits == 0 ? display_max_nits_ : peak_nits;
        if (hdr && (!output_known || output.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
                || !std::isfinite(nits) || nits < 203.0f)) {
            error = !output_known ? "IDXGIOutput6::GetDesc1 unavailable"
                : output.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 ? "Windows HDR is off on the current output"
                : "Display MaxLuminance is unavailable; select an explicit HDR peak";
            hdr = false;
        }
        std::string reason;
        if (!idle(&reason)) {
            failed = true;
            error = "reconfigure: " + reason;
            return false;
        }
        // The only HDR present-pipeline creation site. Java latches failure
        // after this SDR fallback; another attempt needs an explicit HDR retry.
        if (hdr && hdr_pipeline_ == VK_NULL_HANDLE) {
            const VkBool32 enabled = VK_TRUE;
            const VkSpecializationMapEntry entry{0, 0, sizeof(enabled)};
            const VkSpecializationInfo specialization{1, &entry, sizeof(enabled), &enabled};
            const VkFormat hdr_format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            if (!ok(create_output_pipeline(device_, pipeline_layout_, &hdr_format, 1,
                    renderer_shaders::output_modes_present_ps, renderer_shaders::output_modes_present_ps_size,
                    "PresentPS", hdr_pipeline_, &specialization), "HDR10 PresentPS")) {
                vkDestroyPipeline(device_, hdr_pipeline_, nullptr);
                hdr_pipeline_ = VK_NULL_HANDLE;
                failed = false;
                hdr = false;
            }
        }
        // Its frame generation twin; without it HDR frames are not generated.
        if (hdr && frame_generation_requested() && frame_generation_hdr_pipeline_ == VK_NULL_HANDLE) {
            const VkBool32 enabled = VK_TRUE;
            const VkSpecializationMapEntry entry{0, 0, sizeof(enabled)};
            const VkSpecializationInfo specialization{1, &entry, sizeof(enabled), &enabled};
            const VkFormat formats[] = {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                kUiAlphaVkFormat};
            if (create_output_pipeline(device_, pipeline_layout_, formats, 3,
                    renderer_shaders::output_modes_present_frame_generation_ps,
                    renderer_shaders::output_modes_present_frame_generation_ps_size, "PresentFrameGenerationPS",
                    frame_generation_hdr_pipeline_, &specialization) != VK_SUCCESS) {
                vkDestroyPipeline(device_, frame_generation_hdr_pipeline_, nullptr);
                frame_generation_hdr_pipeline_ = VK_NULL_HANDLE;
            }
        }
        for (std::uint32_t i = 0; i < kRingSize; ++i) read_present_time(i);
        // Reset also releases the command list's back-buffer references.
        if (!ok(allocators_[0]->Reset(), "CommandAllocator::Reset")
            || !ok(list_->Reset(allocators_[0].Get(), nullptr), "CommandList::Reset")
            || !ok(list_->Close(), "CommandList::Close")) return false;
        release_frame_images();
        if (!release_world_target()) {
            failed = true;
            error = "reconfigure: a composite still writes the HUD-less target";
            return false;
        }
        // FG §18.0: turning frame generation on or off makes a new swapchain
        // with the feature loaded or unloaded; nothing references the old one.
        if (frame_generation_requested() != frame_generation_) {
            close_swapchain();
            if (!load_frame_generation() || !open_swapchain(hwnd_)) {
                failed = true;
                return false;
            }
        }
        width_ = width;
        height_ = height;
        mode_ = mode;
        monitor_ = MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST);
        window_style_ = GetWindowLongPtrW(hwnd_, GWL_STYLE);
        // Forget any recorded old-format frame, including one whose D3D copy
        // was skipped. It must never reach the newly sized/formatted buffers.
        presented_draw_ = draw_value_;
        draw_ready_ = false;
        for (;;) {
            hdr_ = hdr;
            peak_ = hdr ? std::min(nits, 10000.0f) / 203.0f : 1.0f;
            if (probe_import()
                && ok(swapchain_->ResizeBuffers(kBackBufferCount, width, height, dxgi_format(), swapchain_flags_), "ResizeBuffers")
                && create_frame_images() && set_colour_space()) return true;
            if (!hdr) { failed = true; return false; }
            // No work used this failed candidate. Preserve one reason for
            // Java's existing failHdr latch; retry with a complete SDR ring.
            hdr = false;
            failed = false;
            release_frame_images();
        }
    }

    bool wait_frame_latency() {
        if (failed || latency_waitable_ == nullptr) {
            return false;
        }
        // A skipped present keeps the semaphore count already consumed.
        if (latency_token_) {
            return true;
        }
        const auto begin = std::chrono::steady_clock::now();
        const DWORD result = WaitForSingleObject(latency_waitable_, kLatencyWaitMs);
        const auto ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count());
        ++stats_.latency_waits;
        stats_.latency_wait_ns_sum += ns;
        stats_.latency_wait_ns_max = std::max(stats_.latency_wait_ns_max, ns);
        if (result == WAIT_TIMEOUT) {
            ++stats_.latency_timeouts;
        }
        latency_token_ = result == WAIT_OBJECT_0;
        return latency_token_;
    }

    bool record_present(VkCommandBuffer cmd, VkImageView source, std::uint32_t source_width,
        std::uint32_t source_height, bool source_hdr, DxgiDrawSync& sync) {
        draw_ready_ = false;
        const std::uint64_t value = draw_value_ + 1;
        const auto slot_index = static_cast<std::uint32_t>(value % kRingSize);
        RingImage& slot = ring_[slot_index];
        // The composite's frame source is this frame's only.
        const bool has_source = source_valid_;
        source_valid_ = false;
        std::uint64_t completed = 0;
        if (failed || cmd == VK_NULL_HANDLE || source == VK_NULL_HANDLE
            || source_width == 0 || source_height == 0 || source_hdr != hdr_
            || slot.colour.view == VK_NULL_HANDLE
            || vkGetSemaphoreCounterValue(device_, vk_done_, &completed) != VK_SUCCESS
            || slot.draw_value > completed) return false; // present counts the skip
        read_present_time(slot_index);
        // DLSS Frame Generation from this frame: it shows the world with no
        // screen open (FG §6.4), the trace kept its depth and motion, the
        // composite kept the world alone at the source's size, and the slot
        // holds the render extent.
        const VkPipeline generation_pipeline = hdr_ ? frame_generation_hdr_pipeline_ : frame_generation_sdr_pipeline_;
        const bool generate = frame_generation_ && gameplay_ && has_source && generation_pipeline != VK_NULL_HANDLE
            && world_.view != VK_NULL_HANDLE && world_.width == source_width && world_.height == source_height
            && slot.hudless.view != VK_NULL_HANDLE && slot.depth.image != VK_NULL_HANDLE
            && source_.render.width <= width_ && source_.render.height <= height_;
        std::array<VkDescriptorImageInfo, 2> sampled{
            VkDescriptorImageInfo{VK_NULL_HANDLE, source, VK_IMAGE_LAYOUT_GENERAL},
            VkDescriptorImageInfo{VK_NULL_HANDLE, world_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
        std::array<VkWriteDescriptorSet, 2> writes{};
        std::uint32_t write_count = 0;
        if (slot.source_view != source) {
            writes[write_count++] = sampled_write(slot.set, 0, sampled[0]);
            slot.source_view = source;
        }
        if (generate && slot.world_view != world_.view) {
            writes[write_count++] = sampled_write(slot.set, 2, sampled[1]);
            slot.world_view = world_.view;
        }
        if (write_count != 0) vkUpdateDescriptorSets(device_, write_count, writes.data(), 0, nullptr);
        vkCmdResetQueryPool(cmd, present_queries_, slot_index * 2, 2);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, present_queries_, slot_index * 2);
        VkMemoryBarrier source_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        source_barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        source_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        // Every slot image comes from VK_QUEUE_FAMILY_EXTERNAL with its old
        // contents discarded: the drawn ones for the draw, depth and motion
        // for their copies.
        std::array<VkImageMemoryBarrier, 5> ownership{};
        std::uint32_t ownership_count = 0;
        const auto acquire = [&](const SharedImage& image, VkImageLayout layout, VkAccessFlags access) {
            VkImageMemoryBarrier& barrier = ownership[ownership_count++];
            barrier = VkImageMemoryBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            barrier.dstAccessMask = access;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = layout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            barrier.dstQueueFamilyIndex = queue_family_;
            barrier.image = image.image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        };
        acquire(slot.colour, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        if (generate) {
            acquire(slot.hudless, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            acquire(slot.ui_alpha, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            acquire(slot.depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT);
            acquire(slot.motion, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        constexpr VkPipelineStageFlags draw_stages = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, draw_stages,
            0, 1, &source_barrier, 0, nullptr, ownership_count, ownership.data());
        if (generate) {
            // The frame's depth and motion, at the render extent, from the
            // ring image the composite showed (GENERAL since its trace).
            const VkImageCopy region{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {source_.render.width, source_.render.height, 1}};
            vkCmdCopyImage(cmd, source_.depth, VK_IMAGE_LAYOUT_GENERAL, slot.depth.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            vkCmdCopyImage(cmd, source_.motion, VK_IMAGE_LAYOUT_GENERAL, slot.motion.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }
        std::array<VkRenderingAttachmentInfo, 3> attachments{};
        const VkImageView views[] = {slot.colour.view, slot.hudless.view, slot.ui_alpha.view};
        const std::uint32_t attachment_count = generate ? 3u : 1u;
        for (std::uint32_t i = 0; i < attachment_count; ++i) {
            attachments[i] = VkRenderingAttachmentInfo{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            attachments[i].imageView = views[i];
            attachments[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea.extent = {width_, height_};
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = attachment_count;
        rendering.pColorAttachments = attachments.data();
        vkCmdBeginRendering(cmd, &rendering);
        // Match the old blit: source (0,0)..(copy_width,copy_height) maps to
        // destination (0,copy_height)..(copy_width,0), without scaling.
        // VkViewport's transform (docs.vulkan.org/refpages/latest/refpages/source/VkViewport.html)
        // and FullscreenVS's Y flip give UV = (x, copy_height-y) / source_extent.
        const auto copy_width = std::min(width_, source_width);
        const auto copy_height = std::min(height_, source_height);
        const VkViewport viewport{0, static_cast<float>(copy_height) - static_cast<float>(source_height),
            static_cast<float>(source_width), static_cast<float>(source_height), 0, 1};
        // The uncovered right/bottom strip stays undefined, as in the old
        // UNDEFINED-layout blit: no clear and no edge replication.
        const VkRect2D scissor{{0, 0}, {copy_width, copy_height}};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            generate ? generation_pipeline : hdr_ ? hdr_pipeline_ : sdr_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &slot.set, 0, nullptr);
        OutputControls controls{};
        controls.tone[0] = peak_;
        // The HDR10 dither turns with each present (output_modes.hlsl, TriangularDither).
        controls.source[2] = static_cast<float>(stats_.presents % 65536u);
        vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(controls), &controls);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        // Back to VK_QUEUE_FAMILY_EXTERNAL for the D3D12 queue.
        std::swap(source_barrier.srcAccessMask, source_barrier.dstAccessMask);
        for (std::uint32_t i = 0; i < ownership_count; ++i) {
            VkImageMemoryBarrier& barrier = ownership[i];
            barrier.srcAccessMask = barrier.dstAccessMask;
            barrier.dstAccessMask = 0;
            barrier.oldLayout = barrier.newLayout;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            std::swap(barrier.srcQueueFamilyIndex, barrier.dstQueueFamilyIndex);
        }
        vkCmdPipelineBarrier(cmd, draw_stages, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1, &source_barrier, 0, nullptr, ownership_count, ownership.data());
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, present_queries_, slot_index * 2 + 1);
        sync = DxgiDrawSync{copy_done_, slot.release_value, vk_done_, value};
        slot.draw_value = value;
        slot.time_pending = true;
        slot.frame_generation = generate;
        if (generate) {
            slot.camera = source_.camera;
            slot.render = source_.render;
        }
        draw_value_ = value;
        pending_slot_ = slot_index;
        draw_ready_ = true;
        return true;
    }

    std::uint64_t present() {
        frame_begun_ = false;
        // Minecraft's last submit of the frame has returned.
        streamline::mark(streamline::Marker::render_submit_end);
        const auto frame = static_cast<std::uint32_t>(submits_ % kRingSize);
        ID3D12CommandAllocator* allocator = allocators_[frame].Get();
        // Skipped: nothing drawn since the last present, or this allocator's
        // previous copy is still running.
        if (failed || !draw_ready_ || draw_value_ == presented_draw_
            || !wait_fence(copy_done_fence_.Get(), frame_copy_value_[frame], kFrameWaitMs)) {
            // Keep a failed queued draw retractable after Java's submission
            // fence completes, even when vkDone could not be added.
            if (!failed) draw_ready_ = false;
            capture_requested_ = false;
            ++stats_.skips;
            return 0;
        }
        draw_ready_ = false;
        read_copy_time(frame);
        if (!ok(allocator->Reset(), "CommandAllocator::Reset")
            || !ok(list_->Reset(allocator, nullptr), "CommandList::Reset")) {
            ++stats_.skips;
            return 0;
        }
        RingImage& slot = ring_[pending_slot_];
        // FG §5.1: with frame generation loaded these are Streamline's own
        // buffers, which it presents from; GetCurrentBackBufferIndex must be
        // asked every frame (DLSSGStatus::eFailGetCurrentBackBufferIndexNotCalled).
        ID3D12Resource* back_buffer = back_buffers_[swapchain_->GetCurrentBackBufferIndex()].Get();
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = back_buffer;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        const UINT first_query = kTimestampsPerCopy * frame;
        list_->EndQuery(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, first_query);
        list_->ResourceBarrier(1, &barrier);
        // The ring texture is promoted COMMON -> COPY_SOURCE implicitly.
        list_->CopyResource(back_buffer, slot.colour.texture.Get());
        std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
        list_->ResourceBarrier(1, &barrier);
        list_->EndQuery(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, first_query + 1);
        list_->ResolveQueryData(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, first_query, 2,
            timestamp_readback_.Get(), std::uint64_t{first_query} * sizeof(std::uint64_t));
        const bool capture = capture_requested_ && hdr_ && capture_readback_ && capture_value_ == 0;
        if (capture) {
            // Outside the existing copy timestamp pair: capture must not
            // contaminate D3D copy timing. No extra commands on other frames.
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = slot.colour.texture.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination.pResource = capture_readback_.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination.PlacedFootprint = capture_footprint_;
            list_->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
        // GPU-side wait for Minecraft's draw: the CPU never waits on Vulkan.
        if (!ok(list_->Close(), "CommandList::Close")
            || !ok(queue_->Wait(vk_done_fence_.Get(), draw_value_), "Wait(vkDone)")) {
            ++stats_.skips;
            return 0;
        }
        ID3D12CommandList* lists[] = {list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        presented_draw_ = draw_value_;
        ++submits_;

        // FG §5.0, §7.0: this slot's inputs and its frame's camera, valid
        // until Present, which the queue reaches after Wait(vkDone); or
        // frame generation off for a frame without them.
        streamline::Inputs inputs{};
        if (slot.frame_generation) {
            inputs.depth = slot.depth.texture.Get();
            inputs.motion = slot.motion.texture.Get();
            inputs.hudless = slot.hudless.texture.Get();
            inputs.ui_alpha = slot.ui_alpha.texture.Get();
            inputs.render_width = slot.render.width;
            inputs.render_height = slot.render.height;
            inputs.output_width = width_;
            inputs.output_height = height_;
        }
        const bool generating = streamline::prepare_present(slot.frame_generation ? &inputs : nullptr,
            slot.frame_generation ? &slot.camera : nullptr, kBackBufferCount);
        // FG §22.5: VSync with frame generation needs Streamline's support;
        // without it the generated frames present without waiting, untorn.
        const bool vsync = mode_ == DxgiPresentMode::Fifo && !(generating && !streamline::support().vsync);
        const bool tearing = !vsync && mode_ == DxgiPresentMode::Immediate && tearing_supported_;
        streamline::mark(streamline::Marker::present_start);
        const HRESULT hr = swapchain_->Present(vsync ? 1u : 0u, tearing ? DXGI_PRESENT_ALLOW_TEARING : 0u);
        streamline::mark(streamline::Marker::present_end);
        pacer::presented();
        // Frame generation's GPU time: Streamline holds this queue in Present
        // until DLSS-G's work for the frame has run (sl_dlss_g.h,
        // DLSSGQueueParallelismMode::eBlockPresentingClientQueue), so a
        // timestamp queued after Present lands when it ends; from the copy's
        // end to it is DLSS-G's span on the GPU. Only frames it generated
        // from; a failed list leaves the frame untimed.
        fg_timed_[frame] = generating && timestamp_hz_ != 0 && SUCCEEDED(list_->Reset(allocator, nullptr));
        if (fg_timed_[frame]) {
            list_->EndQuery(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, first_query + 2);
            list_->ResolveQueryData(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, first_query + 2, 1,
                timestamp_readback_.Get(), (std::uint64_t{first_query} + 2) * sizeof(std::uint64_t));
            fg_timed_[frame] = SUCCEEDED(list_->Close());
            if (fg_timed_[frame]) {
                ID3D12CommandList* timed[] = {list_.Get()};
                queue_->ExecuteCommandLists(1, timed);
            }
        }
        // After Present: Streamline holds this queue until frame generation
        // has read the slot's inputs, so copyDone covers them as well.
        if (!ok(queue_->Signal(copy_done_fence_.Get(), ++copy_value_), "Signal(copyDone)")) {
            // The copy is queued without a completion fence: freeze all reuse
            // until shutdown has drained both queues.
            ++stats_.skips;
            return 0;
        }
        slot.release_value = copy_value_;
        frame_copy_value_[frame] = copy_value_;
        copy_time_pending_[frame] = true;
        if (capture) {
            capture_requested_ = false;
            capture_value_ = copy_value_;
        }
        streamline::after_present();
        if (!ok(hr, "Present")) {
            capture_value_ = 0;
            ++stats_.skips;
            return 0;
        }
        if (hr == DXGI_STATUS_OCCLUDED) {
            ++stats_.occluded;
        }
        latency_token_ = false;
        ++stats_.presents;
        stats_.tearing = tearing;
        frame_present_[frame] = ++presented_;
        return presented_;
    }

    std::size_t drain_display_nanos(std::int64_t* values, std::size_t capacity_entries) {
        // Copies that finished since their slot was last reused.
        if (copy_done_fence_ != nullptr) {
            const std::uint64_t completed = copy_done_fence_->GetCompletedValue();
            for (std::uint32_t frame = 0; frame < kRingSize; ++frame) {
                if (copy_time_pending_[frame] && frame_copy_value_[frame] <= completed) {
                    read_copy_time(frame);
                }
            }
        }
        const std::size_t ring = display_.size() / kDisplayValues;
        const std::size_t count = std::min(capacity_entries, display_count_);
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t at = (display_next_ + ring - display_count_ + i) % ring;
            for (std::size_t v = 0; v < kDisplayValues; ++v) {
                values[kDisplayValues * i + v] = display_[kDisplayValues * at + v];
            }
        }
        display_count_ -= count;
        return count;
    }

    void cancel_draw(bool enqueued) {
        if (!draw_ready_) return;
        // Java calls again with false only after its submission fence proves
        // the queued draw without a vkDone signal has completed.
        if (enqueued) { fail(); return; }
        ring_[pending_slot_].time_pending = false;
        ring_[pending_slot_].draw_value = 0;
        --draw_value_; // command buffer was not submitted, or Java has drained it
        draw_ready_ = false;
    }

    // Waits, at most timeout_ns, until Vulkan finished every recorded draw.
    VkResult wait_draws(std::uint64_t timeout_ns) {
        if (vk_done_ == VK_NULL_HANDLE || draw_value_ == 0) return VK_SUCCESS;
        VkSemaphoreWaitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait.semaphoreCount = 1;
        wait.pSemaphores = &vk_done_;
        wait.pValues = &draw_value_;
        return vkWaitSemaphores(device_, &wait, timeout_ns);
    }

    bool request_capture() {
        // A timed-out bench waypoint may have stopped polling. Discard only
        // an already completed readback before accepting another capture.
        if (capture_value_ != 0 && copy_done_fence_->GetCompletedValue() >= capture_value_) {
            capture_value_ = 0;
            ++stats_.skips;
        }
        if (failed || !draw_ready_ || !hdr_ || !capture_readback_ || capture_requested_ || capture_value_ != 0) {
            ++stats_.skips;
            return false;
        }
        capture_requested_ = true;
        return true;
    }

    int read_capture(std::vector<std::uint8_t>& bytes) {
        if (failed || !hdr_ || !capture_readback_ || (!capture_requested_ && capture_value_ == 0)) return -1;
        if (capture_requested_ || copy_done_fence_->GetCompletedValue() < capture_value_) return 0;
        capture_value_ = 0;
        bytes.resize(148 + static_cast<std::size_t>(width_) * height_ * 4);
        void* pixels = nullptr;
        const D3D12_RANGE read{0, static_cast<SIZE_T>(capture_bytes_)};
        if (FAILED(capture_readback_->Map(0, &read, &pixels))) { ++stats_.skips; return -1; }
        // DDS_HEADER + DDS_HEADER_DXT10, little-endian RGB10A2 (R in low bits).
        // https://learn.microsoft.com/windows/win32/direct3ddds/dds-header
        // https://learn.microsoft.com/windows/win32/direct3ddds/dds-header-dxt10
        // No conversion, padding or vertical flip in the stored top-down rows.
        std::array<std::uint32_t, 37> header{};
        header[0] = 0x20534444; // DDS magic
        header[1] = 124;
        header[2] = 0x100f; // CAPS | HEIGHT | WIDTH | PITCH | PIXELFORMAT
        header[3] = height_;
        header[4] = width_;
        header[5] = width_ * 4;
        header[19] = 32; // DDS_PIXELFORMAT
        header[20] = 4; // DDPF_FOURCC
        header[21] = 0x30315844; // DX10
        header[27] = 0x1000; // DDSCAPS_TEXTURE
        header[32] = DXGI_FORMAT_R10G10B10A2_UNORM;
        header[33] = 3; // DDS_DIMENSION_TEXTURE2D
        header[35] = 1; // arraySize
        header[36] = 3; // DDS_ALPHA_MODE_OPAQUE
        std::memcpy(bytes.data(), header.data(), sizeof(header));
        for (std::uint32_t y = 0; y < height_; ++y) {
            const auto* row = static_cast<const std::uint8_t*>(pixels) + capture_footprint_.Offset
                + static_cast<std::size_t>(y) * capture_footprint_.Footprint.RowPitch;
            std::memcpy(bytes.data() + sizeof(header) + static_cast<std::size_t>(y) * width_ * 4, row, width_ * 4);
        }
        const D3D12_RANGE no_write{0, 0};
        capture_readback_->Unmap(0, &no_write);
        return 1;
    }

    int write_capture(const wchar_t* path) {
        std::vector<std::uint8_t> bytes;
        const int result = read_capture(bytes);
        if (result != 1) return result;
        HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        DWORD written = 0;
        const bool saved = file != INVALID_HANDLE_VALUE
            && WriteFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr)
            && written == bytes.size();
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
            if (!saved) DeleteFileW(path);
        }
        if (!saved) ++stats_.skips;
        return saved ? 1 : -1;
    }

    std::size_t drain_present_draws(DxgiPresentDraw* values, std::size_t capacity) {
        for (std::uint32_t i = 0; i < kRingSize; ++i) read_present_time(i);
        const auto count = std::min(capacity, present_count_);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = present_draws_[(present_next_ + present_draws_.size() - present_count_ + i) % present_draws_.size()];
        }
        present_count_ -= count;
        return count;
    }

    DxgiPresentStats drain_stats() {
        DxgiPresentStats drained = stats_;
        drained.streamline = streamline::drain_counters();
        drained.pacer = pacer::drain_stats();
        DXGI_FRAME_STATISTICS_MEDIA media{};
        if (media_ && SUCCEEDED(media_->GetFrameStatisticsMedia(&media))) {
            drained.composition_mode = static_cast<std::int32_t>(media.CompositionMode);
        }
        stats_ = DxgiPresentStats{};
        stats_.tearing = drained.tearing;
        return drained;
    }

    // Waits for both queues and releases everything, the swapchain included.
    // Returns false, releasing nothing, when a queue does not drain in time:
    // objects a pending submit still uses must not be destroyed.
    bool shutdown() {
        failed = true;
        std::string reason;
        if (!idle(&reason)) {
            if (error.empty()) {
                error = "stop: " + reason;
            }
            return false;
        }
        if (!release_world_target()) {
            if (error.empty()) {
                error = "stop: a composite still writes the HUD-less target";
            }
            return false;
        }
        release_frame_images();
        if (device_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, present_queries_, nullptr);
            vkDestroyPipeline(device_, hdr_pipeline_, nullptr);
            vkDestroyPipeline(device_, sdr_pipeline_, nullptr);
            vkDestroyPipeline(device_, frame_generation_hdr_pipeline_, nullptr);
            vkDestroyPipeline(device_, frame_generation_sdr_pipeline_, nullptr);
            vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
            vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
            vkDestroySampler(device_, sampler_, nullptr);
        }
        present_queries_ = VK_NULL_HANDLE;
        hdr_pipeline_ = sdr_pipeline_ = VK_NULL_HANDLE;
        frame_generation_hdr_pipeline_ = frame_generation_sdr_pipeline_ = VK_NULL_HANDLE;
        pipeline_layout_ = VK_NULL_HANDLE;
        set_layout_ = VK_NULL_HANDLE;
        sampler_ = VK_NULL_HANDLE;
        for (VkSemaphore* semaphore : {&vk_done_, &copy_done_}) {
            if (*semaphore != VK_NULL_HANDLE) {
                vkDestroySemaphore(device_, *semaphore, nullptr);
                *semaphore = VK_NULL_HANDLE;
            }
        }
        close_swapchain();
        list_.Reset();
        for (ComPtr<ID3D12CommandAllocator>& allocator : allocators_) {
            allocator.Reset();
        }
        timestamps_.Reset();
        timestamp_readback_.Reset();
        vk_done_fence_.Reset();
        copy_done_fence_.Reset();
        // SL §2.15: Streamline's proxies go, then Streamline, before the
        // device it was given.
        queue_proxy_.Reset();
        factory_proxy_.Reset();
        device_proxy_.Reset();
        if (streamline_) streamline::unload(d3d_.Get());
        streamline_ = false;
        frame_generation_ = false;
        queue_.Reset();
        d3d_.Reset();
        factory_.Reset();
        if (fence_event_ != nullptr) {
            CloseHandle(fence_event_);
            fence_event_ = nullptr;
        }
        return true;
    }

private:
    bool ok(HRESULT hr, const char* what) noexcept {
        if (SUCCEEDED(hr)) {
            return true;
        }
        failed = true;
        char text[160];
        std::snprintf(text, sizeof(text), "%s hr=0x%08lX", what, static_cast<unsigned long>(hr));
        try { error = text; } catch (...) { } // even reporting failure cannot escape a frame
        return false;
    }

    bool ok(VkResult result, const char* what) noexcept {
        if (result == VK_SUCCESS) {
            return true;
        }
        failed = true;
        char text[160];
        std::snprintf(text, sizeof(text), "%s VkResult=%d", what, static_cast<int>(result));
        try { error = text; } catch (...) { }
        return false;
    }

    DXGI_FORMAT dxgi_format() const { return hdr_ ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_B8G8R8A8_UNORM; }
    VkFormat vk_format() const { return hdr_ ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_B8G8R8A8_UNORM; }

    bool create_present_pipeline() {
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!ok(vkCreateSampler(device_, &sampler, nullptr, &sampler_), "vkCreateSampler(present)")) return false;
        // Binding 2 is the composite's world alone, which only
        // PresentFrameGenerationPS reads.
        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &sampler_},
            {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set.bindingCount = 3;
        set.pBindings = bindings;
        if (!ok(vkCreateDescriptorSetLayout(device_, &set, nullptr, &set_layout_), "vkCreateDescriptorSetLayout(present)")) return false;
        const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(OutputControls)};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &set_layout_;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        if (!ok(vkCreatePipelineLayout(device_, &layout, nullptr, &pipeline_layout_), "vkCreatePipelineLayout(present)")) return false;
        VkBool32 hdr = VK_FALSE;
        const VkSpecializationMapEntry entry{0, 0, sizeof(hdr)};
        const VkSpecializationInfo specialization{1, &entry, sizeof(hdr), &hdr};
        const VkFormat sdr_format = VK_FORMAT_B8G8R8A8_UNORM;
        if (!ok(create_output_pipeline(device_, pipeline_layout_, &sdr_format, 1,
                renderer_shaders::output_modes_present_ps, renderer_shaders::output_modes_present_ps_size,
                "PresentPS", sdr_pipeline_, &specialization), "SDR PresentPS")) return false;
        // Its frame generation twin; without it SDR frames are not generated.
        const VkFormat generation_formats[] = {sdr_format, sdr_format, kUiAlphaVkFormat};
        if (create_output_pipeline(device_, pipeline_layout_, generation_formats, 3,
                renderer_shaders::output_modes_present_frame_generation_ps,
                renderer_shaders::output_modes_present_frame_generation_ps_size, "PresentFrameGenerationPS",
                frame_generation_sdr_pipeline_, &specialization) != VK_SUCCESS) {
            vkDestroyPipeline(device_, frame_generation_sdr_pipeline_, nullptr);
            frame_generation_sdr_pipeline_ = VK_NULL_HANDLE;
        }
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical_device_, &properties);
        timestamp_period_ = properties.limits.timestampPeriod;
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &count, families.data());
        if (queue_family_ >= count || families[queue_family_].timestampValidBits == 0) return false;
        const auto bits = families[queue_family_].timestampValidBits;
        timestamp_mask_ = bits >= 64 ? UINT64_MAX : (1ull << bits) - 1;
        VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queries.queryCount = kRingSize * 2;
        return ok(vkCreateQueryPool(device_, &queries, nullptr, &present_queries_), "vkCreateQueryPool(present)");
    }

    bool read_output(DXGI_OUTPUT_DESC1& desc) {
        composition_ = -1;
        ComPtr<IDXGIOutput> containing, output;
        ComPtr<IDXGIOutput6> output6;
        ComPtr<IDXGIAdapter1> old_adapter, adapter;
        DXGI_OUTPUT_DESC identity{};
        DXGI_ADAPTER_DESC1 adapter_desc{};
        if (FAILED(swapchain_base_->GetContainingOutput(&containing)) || FAILED(containing->GetDesc(&identity))
            || FAILED(containing->GetParent(IID_PPV_ARGS(&old_adapter)))
            || FAILED(old_adapter->GetDesc1(&adapter_desc))) return false;
        // GetContainingOutput identifies the current swapchain output, but
        // colour data must come from the equivalent output of a current factory.
        // https://learn.microsoft.com/windows/win32/api/dxgi1_6/nf-dxgi1_6-idxgioutput6-getdesc1
        if (!factory_->IsCurrent()) {
            ComPtr<IDXGIFactory5> refreshed;
            if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&refreshed)))) return false;
            factory_ = refreshed;
        }
        if (FAILED(factory_->EnumAdapterByLuid(adapter_desc.AdapterLuid, IID_PPV_ARGS(&adapter)))) return false;
        for (UINT i = 0; ; ++i) {
            ComPtr<IDXGIOutput> candidate;
            if (FAILED(adapter->EnumOutputs(i, &candidate))) break;
            DXGI_OUTPUT_DESC candidate_desc{};
            if (SUCCEEDED(candidate->GetDesc(&candidate_desc)) && candidate_desc.Monitor == identity.Monitor) {
                output = candidate;
                break;
            }
        }
        if (!output || FAILED(output.As(&output6)) || FAILED(output6->GetDesc1(&desc))) return false;
        // DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAGS of this output: fullscreen 1,
        // windowed 2, cursor stretched 4. The same build measures differently
        // with and without it, so the bench records it with every run.
        // https://learn.microsoft.com/windows/win32/api/dxgi1_6/nf-dxgi1_6-idxgioutput6-checkhardwarecompositionsupport
        UINT composition = 0;
        if (SUCCEEDED(output6->CheckHardwareCompositionSupport(&composition))) composition_ = static_cast<int>(composition);
        return true;
    }

    bool set_colour_space() {
        const auto space = hdr_ ? DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        UINT support = 0;
        // A successful HRESULT alone does not authorize PQ presentation.
        // https://learn.microsoft.com/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiswapchain3-checkcolorspacesupport
        if (!ok(swapchain_base_->CheckColorSpaceSupport(space, &support), "CheckColorSpaceSupport")) return false;
        if ((support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) == 0) {
            error = "DXGI colour space has no PRESENT support";
            return false;
        }
        return ok(swapchain_base_->SetColorSpace1(space), "SetColorSpace1")
            // No invented mastering/content metadata in either output mode.
            && ok(swapchain_base_->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_NONE, 0, nullptr), "SetHDRMetaData(NONE)");
    }

    bool open_vulkan() {
        const device::SharedDeviceRecord shared = device::shared_device_record();
        physical_device_ = shared.physical_device;
        device_ = shared.device;
        if (device_ == VK_NULL_HANDLE || !shared.win32_interop) {
            error = device_ == VK_NULL_HANDLE ? "shared-device-missing" : "vk-external-win32-extensions-missing";
            return false;
        }
        get_memory_handle_properties_ = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(
            vkGetDeviceProcAddr(device_, "vkGetMemoryWin32HandlePropertiesKHR"));
        import_semaphore_ = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(
            vkGetDeviceProcAddr(device_, "vkImportSemaphoreWin32HandleKHR"));
        if (get_memory_handle_properties_ == nullptr || import_semaphore_ == nullptr) {
            error = "vk-external-win32-functions-missing";
            return false;
        }
        return probe_import();
    }

    // Import probe: a D3D12 committed texture must be importable as the ring
    // image (colour attachment) and a D3D12 fence as a timeline semaphore.
    bool probe_import() {
        VkFormatProperties format{};
        vkGetPhysicalDeviceFormatProperties(physical_device_, vk_format(), &format);
        VkPhysicalDeviceExternalImageFormatInfo external_info{};
        external_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
        external_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        VkPhysicalDeviceImageFormatInfo2 format_info{};
        format_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        format_info.pNext = &external_info;
        format_info.format = vk_format();
        format_info.type = VK_IMAGE_TYPE_2D;
        format_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        format_info.usage = kRingUsage;
        VkExternalImageFormatProperties external_image{};
        external_image.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 image{};
        image.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        image.pNext = &external_image;
        const VkResult image_result =
            vkGetPhysicalDeviceImageFormatProperties2(physical_device_, &format_info, &image);
        memory_features_ = external_image.externalMemoryProperties.externalMemoryFeatures;

        VkSemaphoreTypeCreateInfo timeline{};
        timeline.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkPhysicalDeviceExternalSemaphoreInfo semaphore_info{};
        semaphore_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
        semaphore_info.pNext = &timeline;
        semaphore_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
        VkExternalSemaphoreProperties semaphore{};
        semaphore.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
        vkGetPhysicalDeviceExternalSemaphoreProperties(physical_device_, &semaphore_info, &semaphore);
        semaphore_features_ = semaphore.externalSemaphoreFeatures;

        if ((format.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) == 0
            || image_result != VK_SUCCESS
            || (external_image.externalMemoryProperties.compatibleHandleTypes
                & VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT) == 0
            || (memory_features_ & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0
            || (semaphore.compatibleHandleTypes & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT) == 0
            || (semaphore_features_ & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) == 0) {
            error = "d3d12-import-unsupported colorAttachment="
                + std::to_string((format.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0)
                + " imageVkResult=" + std::to_string(static_cast<int>(image_result))
                + " memoryFeatures=" + std::to_string(memory_features_)
                + " semaphoreFeatures=" + std::to_string(semaphore_features_);
            return false;
        }
        return true;
    }

    bool open_d3d12() {
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &id;
        vkGetPhysicalDeviceProperties2(physical_device_, &properties);
        if (id.deviceLUIDValid != VK_TRUE) {
            error = "vk-device-luid-invalid";
            return false;
        }
        static_assert(sizeof(LUID) == VK_LUID_SIZE);
        std::memcpy(&luid_, id.deviceLUID, sizeof(LUID));

        ComPtr<IDXGIAdapter1> adapter;
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        D3D12_QUERY_HEAP_DESC query_desc{};
        query_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        query_desc.Count = kTimestampsPerCopy * kRingSize;
        D3D12_HEAP_PROPERTIES readback_heap{};
        readback_heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC readback{};
        readback.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        readback.Width = std::uint64_t{kTimestampsPerCopy} * kRingSize * sizeof(std::uint64_t);
        readback.Height = 1;
        readback.DepthOrArraySize = 1;
        readback.MipLevels = 1;
        readback.SampleDesc.Count = 1;
        readback.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        // MH §3.0: slInit before any hooked call could run. Without Streamline
        // (no SDK at build, no DLLs, an unsigned interposer, another vendor)
        // the presenter runs as before, and the omission is reported.
        const bool streamline_loaded = streamline::load();
        bool opened = ok(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)), "CreateDXGIFactory2")
            && ok(factory_->EnumAdapterByLuid(luid_, IID_PPV_ARGS(&adapter)), "EnumAdapterByLuid")
            && ok(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d_)),
                "D3D12CreateDevice");
        // MH §4.1, §5.1: Streamline gets the base device, then proxies of the
        // device and the factory. The proxy device makes the queue
        // (FunctionHookID::eID3D12Device_CreateCommandQueue) and the proxy
        // factory the swapchain; the queue's base runs the presenter's work.
        streamline_ = opened && streamline_loaded && streamline::attach_device(d3d_.Get(), &luid_, sizeof(LUID));
        if (streamline_) {
            // Each proxy comes back with its own reference, which `As` takes
            // over as the interface the presenter calls.
            ComPtr<IUnknown> device_proxy, factory_proxy, queue_base;
            void* device = d3d_.Get();
            void* factory = factory_.Get();
            streamline_ = streamline::upgrade(&device) && (device_proxy.Attach(static_cast<IUnknown*>(device)), true)
                && SUCCEEDED(device_proxy.As(&device_proxy_))
                && streamline::upgrade(&factory) && (factory_proxy.Attach(static_cast<IUnknown*>(factory)), true)
                && SUCCEEDED(factory_proxy.As(&factory_proxy_))
                && SUCCEEDED(device_proxy_->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue_proxy_)));
            if (streamline_) {
                queue_base.Attach(static_cast<IUnknown*>(streamline::base(queue_proxy_.Get())));
                streamline_ = queue_base && SUCCEEDED(queue_base.As(&queue_));
            }
            if (!streamline_) {
                // A half-made integration would never call presentCommon:
                // Streamline is left out for this presenter.
                queue_.Reset();
                queue_proxy_.Reset();
                factory_proxy_.Reset();
                device_proxy_.Reset();
            }
        }
        if (!streamline_ && streamline::loaded()) streamline::unload(d3d_.Get());
        opened = opened
            && (queue_ || ok(d3d_->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue_)), "CreateCommandQueue"));
        for (ComPtr<ID3D12CommandAllocator>& allocator : allocators_) {
            opened = opened
                && ok(d3d_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
                    "CreateCommandAllocator");
        }
        opened = opened
            && ok(d3d_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators_[0].Get(), nullptr,
                      IID_PPV_ARGS(&list_)),
                "CreateCommandList")
            && ok(list_->Close(), "CommandList::Close")
            && ok(d3d_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&vk_done_fence_)), "CreateFence")
            && ok(d3d_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&copy_done_fence_)), "CreateFence")
            && import_fence(vk_done_fence_.Get(), vk_done_)
            && import_fence(copy_done_fence_.Get(), copy_done_)
            && ok(d3d_->CreateQueryHeap(&query_desc, IID_PPV_ARGS(&timestamps_)), "CreateQueryHeap")
            // Readback resources start in, and stay in, COPY_DEST.
            && ok(d3d_->CreateCommittedResource(&readback_heap, D3D12_HEAP_FLAG_NONE, &readback,
                      D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&timestamp_readback_)),
                "CreateCommittedResource(timestamps)");
        if (!opened) {
            return false;
        }
        if (FAILED(queue_->GetTimestampFrequency(&timestamp_hz_))) {
            timestamp_hz_ = 0;  // no copy timing; presentation is unaffected
        }
        fence_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (fence_event_ == nullptr) {
            error = "CreateEventW failed";
            return false;
        }
        return true;
    }

    bool import_fence(ID3D12Fence* fence, VkSemaphore& semaphore) {
        HANDLE handle = nullptr;
        if (!ok(d3d_->CreateSharedHandle(fence, nullptr, GENERIC_ALL, nullptr, &handle),
                "CreateSharedHandle(fence)")) {
            return false;
        }
        VkSemaphoreTypeCreateInfo timeline{};
        timeline.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        info.pNext = &timeline;
        VkResult result = vkCreateSemaphore(device_, &info, nullptr, &semaphore);
        if (result == VK_SUCCESS) {
            // flags 0: a permanent import (TEMPORARY is invalid for timeline).
            VkImportSemaphoreWin32HandleInfoKHR import{};
            import.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR;
            import.semaphore = semaphore;
            import.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
            import.handle = handle;
            result = import_semaphore_(device_, &import);
        }
        CloseHandle(handle);
        return ok(result, "import D3D12 fence");
    }

    // The swapchain made next has frame generation exactly when it is
    // requested and Streamline loaded it; a refusal is kept, so the setting
    // cannot reconfigure every frame.
    bool load_frame_generation() {
        const bool requested = frame_generation_requested();
        if (streamline_) streamline::set_frame_generation_loaded(requested);
        frame_generation_ = requested && streamline::frame_generation_loaded();
        if (requested && !frame_generation_) generation_refused_ = true;
        return true;
    }

    // No reference to the swapchain or its buffers survives this.
    void close_swapchain() {
        media_.Reset();
        swapchain_base_.Reset();
        swapchain_.Reset();
        if (latency_waitable_ != nullptr) {
            CloseHandle(latency_waitable_);
            latency_waitable_ = nullptr;
        }
        latency_token_ = false;
    }

    bool open_swapchain(HWND hwnd) {
        BOOL allow_tearing = FALSE;
        tearing_supported_ = SUCCEEDED(factory_->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                                 &allow_tearing, static_cast<UINT>(sizeof(allow_tearing))))
            && allow_tearing == TRUE;
        // FG §12.1: with frame generation loaded Streamline owns the
        // frame-latency waitable and paces through Reflex; without it the
        // presenter keeps its own.
        swapchain_flags_ = frame_generation_ ? 0u : static_cast<UINT>(DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT);
        if (tearing_supported_) {
            swapchain_flags_ |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        }
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = width_;
        desc.Height = height_;
        desc.Format = dxgi_format();
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = kBackBufferCount;
        desc.Scaling = DXGI_SCALING_NONE;
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        desc.Flags = swapchain_flags_;
        // MH §4.1: through the proxy factory on the proxy queue, Streamline
        // hooks the swapchain's Present, GetBuffer, ResizeBuffers and
        // GetCurrentBackBufferIndex; every other call goes to its base.
        ComPtr<IDXGISwapChain1> swapchain;
        IDXGIFactory2* factory = streamline_ ? factory_proxy_.Get() : factory_.Get();
        IUnknown* queue = streamline_ ? static_cast<IUnknown*>(queue_proxy_.Get()) : queue_.Get();
        if (!ok(factory->CreateSwapChainForHwnd(queue, hwnd, &desc, nullptr, nullptr, &swapchain),
                "CreateSwapChainForHwnd")
            || !ok(swapchain.As(&swapchain_), "IDXGISwapChain4")) {
            return false;
        }
        if (streamline_) {
            ComPtr<IDXGISwapChain> base;
            base.Attach(static_cast<IDXGISwapChain*>(streamline::base(swapchain_.Get())));
            if (!base || !ok(base.As(&swapchain_base_), "IDXGISwapChain4(base)")) {
                failed = true;
                error = "streamline-swapchain-base-missing";
                return false;
            }
        } else {
            swapchain_base_ = swapchain_;
        }
        // Minecraft (SDL) owns fullscreen; DXGI must not toggle it.
        if (!ok(factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER), "MakeWindowAssociation")) {
            return false;
        }
        if (!frame_generation_) {
            // Frame pacing waits on this before each frame.
            if (!ok(swapchain_base_->SetMaximumFrameLatency(kMaxFrameLatency), "SetMaximumFrameLatency")) {
                return false;
            }
            latency_waitable_ = swapchain_base_->GetFrameLatencyWaitableObject();
        }
        // Optional: the composition mode for the per-second log.
        const bool media_stats = SUCCEEDED(swapchain_base_.As(&media_));

        UINT composition = 0;
        ComPtr<IDXGIOutput> output;
        ComPtr<IDXGIOutput6> output6;
        const bool composition_known = SUCCEEDED(swapchain_base_->GetContainingOutput(&output))
            && SUCCEEDED(output.As(&output6))
            && SUCCEEDED(output6->CheckHardwareCompositionSupport(&composition));
        char text[320];
        std::snprintf(text, sizeof(text),
            "luid=%08lX:%08lX size=%ux%u tearingSupported=%d hwComposition=%s(0x%X fullscreen=1"
            " windowed=2 cursorStretched=4) memoryImportFeatures=0x%X semaphoreImportFeatures=0x%X"
            " mediaStats=%d timestampHz=%llu frameGeneration=%d",
            static_cast<unsigned long>(luid_.HighPart), static_cast<unsigned long>(luid_.LowPart),
            width_, height_, tearing_supported_ ? 1 : 0, composition_known ? "known" : "unknown",
            composition, memory_features_, semaphore_features_, media_stats ? 1 : 0,
            static_cast<unsigned long long>(timestamp_hz_), frame_generation_ ? 1 : 0);
        summary = std::string(text) + " " + streamline::report();
        return true;
    }

    bool create_frame_images() {
        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * kRingSize}, {VK_DESCRIPTOR_TYPE_SAMPLER, kRingSize}};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = kRingSize;
        pool.poolSizeCount = 2;
        pool.pPoolSizes = sizes;
        if (!ok(vkCreateDescriptorPool(device_, &pool, nullptr, &descriptor_pool_), "vkCreateDescriptorPool(present)")) return false;
        for (UINT i = 0; i < kBackBufferCount; ++i) {
            if (!ok(swapchain_->GetBuffer(i, IID_PPV_ARGS(&back_buffers_[i])), "GetBuffer")) {
                return false;
            }
        }
        for (RingImage& slot : ring_) {
            slot.release_value = copy_value_;
            VkDescriptorSetAllocateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            set.descriptorPool = descriptor_pool_;
            set.descriptorSetCount = 1;
            set.pSetLayouts = &set_layout_;
            if (!create_shared_image(slot.colour, dxgi_format(), vk_format(), width_, height_,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kRingUsage, "ring")
                || !ok(vkAllocateDescriptorSets(device_, &set, &slot.set), "vkAllocateDescriptorSets(present)")) {
                return false;
            }
            // FG §5.1: the inputs beside the frame, at the swapchain size so
            // a render extent of any quality setting fits.
            if (frame_generation_
                && (!create_shared_image(slot.hudless, dxgi_format(), vk_format(), width_, height_,
                        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kRingUsage, "hudless")
                    || !create_shared_image(slot.ui_alpha, kUiAlphaFormat, kUiAlphaVkFormat, width_, height_,
                        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kRingUsage, "ui alpha")
                    || !create_shared_image(slot.depth, kDepthFormat, kDepthVkFormat, width_, height_,
                        D3D12_RESOURCE_FLAG_NONE, kCopyUsage, "depth")
                    || !create_shared_image(slot.motion, kMotionFormat, kMotionVkFormat, width_, height_,
                        D3D12_RESOURCE_FLAG_NONE, kCopyUsage, "motion"))) {
                return false;
            }
        }
        return !hdr_ || create_capture_buffer();
    }

    // A D3D12 committed texture imported into Vulkan with matching format,
    // extent, one mip and one layer, bound to a dedicated import.
    bool create_shared_image(SharedImage& image, DXGI_FORMAT format, VkFormat vk_image_format,
        std::uint32_t width, std::uint32_t height, D3D12_RESOURCE_FLAGS flags, VkImageUsageFlags usage,
        const char* what) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Flags = flags;
        HANDLE handle = nullptr;
        if (!ok(d3d_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
                    D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&image.texture)),
                what)
            || !ok(d3d_->CreateSharedHandle(image.texture.Get(), nullptr, GENERIC_ALL, nullptr, &handle),
                "CreateSharedHandle(texture)")) {
            return false;
        }

        VkExternalMemoryImageCreateInfo external{};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        VkImageCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.pNext = &external;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = vk_image_format;
        info.extent = VkExtent3D{width, height, 1};
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkMemoryWin32HandlePropertiesKHR handle_properties{};
        handle_properties.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR;
        VkMemoryRequirements requirements{};
        bool imported = ok(vkCreateImage(device_, &info, nullptr, &image.image), "vkCreateImage(shared)")
            && ok(get_memory_handle_properties_(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
                      handle, &handle_properties),
                "vkGetMemoryWin32HandlePropertiesKHR");
        if (imported) {
            vkGetImageMemoryRequirements(device_, image.image, &requirements);
            VkMemoryDedicatedAllocateInfo dedicated{};
            dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            dedicated.image = image.image;
            VkImportMemoryWin32HandleInfoKHR import{};
            import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
            import.pNext = &dedicated;
            import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
            import.handle = handle;
            VkMemoryAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocate.pNext = &import;
            allocate.allocationSize = requirements.size;
            allocate.memoryTypeIndex =
                memory_type(requirements.memoryTypeBits & handle_properties.memoryTypeBits);
            imported = ok(allocate.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FORMAT_NOT_SUPPORTED : VK_SUCCESS,
                           "shared memory type")
                && ok(vkAllocateMemory(device_, &allocate, nullptr, &image.memory), "vkAllocateMemory(shared)")
                && ok(vkBindImageMemory(device_, image.image, image.memory, 0), "vkBindImageMemory(shared)");
        }
        CloseHandle(handle);
        if (!imported) return false;
        // Copy destinations need no view.
        if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return true;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = image.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = vk_image_format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return ok(vkCreateImageView(device_, &view, nullptr, &image.view), "vkCreateImageView(shared)");
    }

    void release_shared_image(SharedImage& image) {
        if (image.view != VK_NULL_HANDLE) vkDestroyImageView(device_, image.view, nullptr);
        if (image.image != VK_NULL_HANDLE) vkDestroyImage(device_, image.image, nullptr);
        if (image.memory != VK_NULL_HANDLE) vkFreeMemory(device_, image.memory, nullptr);
        image = SharedImage{};
    }

    // The composite's second target (dxgi_hudless_target): device-local,
    // drawn by the composite and sampled by PresentFrameGenerationPS in the
    // same submit. Nothing here fails the presenter; without it no frame is
    // generated.
    bool create_world_target(std::uint32_t width, std::uint32_t height, VkFormat format) {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = VkExtent3D{width, height, 1};
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        // Usually the second composite attachment. For a selected block the
        // host copies the world here after Minecraft has drawn the outline.
        info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device_, &info, nullptr, &world_.image) != VK_SUCCESS) return false;
        VkMemoryRequirements requirements{};
        vkGetImageMemoryRequirements(device_, world_.image, &requirements);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = world_.image;
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.pNext = &dedicated;
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = memory_type(requirements.memoryTypeBits);
        if (allocate.memoryTypeIndex == UINT32_MAX
            || vkAllocateMemory(device_, &allocate, nullptr, &world_.memory) != VK_SUCCESS
            || vkBindImageMemory(device_, world_.image, world_.memory, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = world_.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device_, &view, nullptr, &world_.view) != VK_SUCCESS) return false;
        world_.width = width;
        world_.height = height;
        world_.format = format;
        return true;
    }

    // The composite writes the target in Minecraft's submits, which vkDone
    // covers only when the present draw followed: it is released after the
    // last composite that wrote it, or kept (false) while that may still run.
    bool release_world_target() {
        if (world_.image != VK_NULL_HANDLE && world_wait_ != nullptr && world_written_ != 0
            && !world_wait_(world_written_, kIdleWaitNs)) {
            return false;
        }
        if (world_.view != VK_NULL_HANDLE) vkDestroyImageView(device_, world_.view, nullptr);
        if (world_.image != VK_NULL_HANDLE) vkDestroyImage(device_, world_.image, nullptr);
        if (world_.memory != VK_NULL_HANDLE) vkFreeMemory(device_, world_.memory, nullptr);
        world_ = WorldTarget{};
        world_wait_ = nullptr;
        world_written_ = 0;
        world_target_stale_ = false;
        source_valid_ = false;
        return true;
    }

    std::uint32_t memory_type(std::uint32_t bits) const {
        VkPhysicalDeviceMemoryProperties properties{};
        vkGetPhysicalDeviceMemoryProperties(physical_device_, &properties);
        std::uint32_t fallback = UINT32_MAX;
        for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) == 0) {
                continue;
            }
            if ((properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                return i;
            }
            fallback = std::min(fallback, i);
        }
        return fallback;
    }

    // Both queues are idle.
    void release_frame_images() {
        capture_requested_ = false;
        capture_value_ = 0;
        capture_readback_.Reset();
        for (RingImage& slot : ring_) {
            for (SharedImage* image : {&slot.colour, &slot.hudless, &slot.ui_alpha, &slot.depth, &slot.motion}) {
                release_shared_image(*image);
            }
            slot = RingImage{};
        }
        if (descriptor_pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
            descriptor_pool_ = VK_NULL_HANDLE;
        }
        for (ComPtr<ID3D12Resource>& buffer : back_buffers_) {
            buffer.Reset();
        }
    }

    // Waits, at most the idle timeout each, until Vulkan finished every
    // recorded draw and the D3D12 queue drained.
    bool idle(std::string* reason) {
        if (const VkResult result = wait_draws(kIdleWaitNs); result != VK_SUCCESS) {
            if (reason != nullptr) {
                *reason = "Vulkan draw wait VkResult=" + std::to_string(static_cast<int>(result));
            }
            return false;
        }
        if (queue_ && copy_done_fence_ && fence_event_ != nullptr
            && (FAILED(queue_->Signal(copy_done_fence_.Get(), ++copy_value_))
                || !wait_fence(copy_done_fence_.Get(), copy_value_, kIdleWaitMs))) {
            if (reason != nullptr) {
                *reason = "D3D12 queue drain timed out";
            }
            return false;
        }
        return true;
    }

    bool wait_fence(ID3D12Fence* fence, std::uint64_t value, DWORD timeout_ms) {
        const ULONGLONG deadline = GetTickCount64() + timeout_ms;
        while (fence->GetCompletedValue() < value) {
            const ULONGLONG now = GetTickCount64();
            if (now >= deadline || FAILED(fence->SetEventOnCompletion(value, fence_event_))) {
                return false;
            }
            WaitForSingleObject(fence_event_, static_cast<DWORD>(deadline - now));
        }
        return true;
    }

    bool create_capture_buffer() {
        const auto texture = ring_[0].colour.texture->GetDesc();
        d3d_->GetCopyableFootprints(&texture, 0, 1, 0, &capture_footprint_, nullptr, nullptr, &capture_bytes_);
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = capture_bytes_;
        buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        return ok(d3d_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&capture_readback_)), "CreateCommittedResource(capture)");
    }

    void read_present_time(std::uint32_t index) {
        auto& slot = ring_[index];
        if (!slot.time_pending || present_queries_ == VK_NULL_HANDLE) return;
        std::uint64_t completed = 0;
        if (vkGetSemaphoreCounterValue(device_, vk_done_, &completed) != VK_SUCCESS || completed < slot.draw_value) return;
        std::uint64_t ticks[2]{};
        slot.time_pending = false;
        if (vkGetQueryPoolResults(device_, present_queries_, index * 2, 2, sizeof(ticks), ticks,
                sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) { ++stats_.skips; return; }
        const auto nanos = [this](std::uint64_t value) {
            return static_cast<std::uint64_t>(
                std::llround(static_cast<double>(value & timestamp_mask_) * timestamp_period_));
        };
        DxgiPresentDraw& draw = present_draws_[present_next_];
        draw.micros = static_cast<std::uint64_t>(std::llround(
            static_cast<double>((ticks[1] - ticks[0]) & timestamp_mask_) * timestamp_period_ / 1000.0));
        draw.begin_ns = nanos(ticks[0]);
        draw.end_ns = nanos(ticks[1]);
        present_next_ = (present_next_ + 1) % present_draws_.size();
        present_count_ = std::min(present_count_ + 1, present_draws_.size());
    }

    // The copy that last used `frame` has completed (present waited for it).
    void read_copy_time(std::uint32_t frame) {
        if (!copy_time_pending_[frame] || timestamp_hz_ == 0) {
            return;
        }
        copy_time_pending_[frame] = false;
        const SIZE_T begin = std::size_t{kTimestampsPerCopy} * frame * sizeof(std::uint64_t);
        const D3D12_RANGE read{begin, begin + kTimestampsPerCopy * sizeof(std::uint64_t)};
        const D3D12_RANGE written{0, 0};
        void* data = nullptr;
        if (FAILED(timestamp_readback_->Map(0, &read, &data))) {
            return;
        }
        std::uint64_t ticks[kTimestampsPerCopy]{};
        std::memcpy(ticks, static_cast<const std::uint8_t*>(data) + begin, sizeof(ticks));
        timestamp_readback_->Unmap(0, &written);
        const auto nanos = [this](std::uint64_t value) {
            return static_cast<std::uint64_t>(static_cast<double>(value) * 1e9 / static_cast<double>(timestamp_hz_));
        };
        if (ticks[1] > ticks[0]) {
            const std::uint64_t ns = nanos(ticks[1] - ticks[0]);
            ++stats_.copy_samples;
            stats_.copy_ns_sum += ns;
            stats_.copy_ns_max = std::max(stats_.copy_ns_max, ns);
            const bool fg = fg_timed_[frame] && ticks[2] > ticks[1];
            if (fg) {
                const std::uint64_t fg_ns = nanos(ticks[2] - ticks[1]);
                ++stats_.frame_generation_samples;
                stats_.frame_generation_ns_sum += fg_ns;
                stats_.frame_generation_ns_max = std::max(stats_.frame_generation_ns_max, fg_ns);
            }
            if (frame_present_[frame] != 0) {
                push_display(frame_present_[frame], ticks[0], ticks[1], fg ? ticks[2] : 0);
            }
        }
        fg_timed_[frame] = false;
        frame_present_[frame] = 0;
    }

    // A present shows when its copy ends (a tearing flip waits for nothing
    // else). The end is taken to System.nanoTime()'s clock, which is
    // QueryPerformanceCounter's, through the queue's clock calibration.
    void push_display(std::uint64_t number, std::uint64_t begin_ticks, std::uint64_t gpu_ticks,
        std::uint64_t frame_generation_ticks) {
        const auto now = std::chrono::steady_clock::now();
        if (calibration_qpc_ == 0 || now - calibrated_at_ > std::chrono::milliseconds(500)) {
            UINT64 gpu = 0;
            UINT64 qpc = 0;
            if (SUCCEEDED(queue_->GetClockCalibration(&gpu, &qpc))) {
                calibration_gpu_ = gpu;
                calibration_qpc_ = qpc;
                calibrated_at_ = now;
            }
            LARGE_INTEGER frequency{};
            if (qpc_hz_ == 0 && QueryPerformanceFrequency(&frequency)) {
                qpc_hz_ = static_cast<double>(frequency.QuadPart);
            }
        }
        if (calibration_qpc_ == 0 || qpc_hz_ == 0 || timestamp_hz_ == 0) {
            return;
        }
        const double offset = static_cast<double>(static_cast<std::int64_t>(gpu_ticks - calibration_gpu_));
        const double nanos = static_cast<double>(calibration_qpc_) / qpc_hz_ * 1e9
            + offset * 1e9 / static_cast<double>(timestamp_hz_);
        const std::size_t ring = display_.size() / kDisplayValues;
        const auto gpu_nanos = [this](std::uint64_t ticks) {
            return static_cast<std::int64_t>(
                static_cast<double>(ticks) * 1e9 / static_cast<double>(timestamp_hz_));
        };
        std::int64_t* entry = &display_[kDisplayValues * display_next_];
        entry[0] = static_cast<std::int64_t>(number);
        entry[1] = static_cast<std::int64_t>(nanos);
        entry[2] = gpu_nanos(begin_ticks);
        entry[3] = gpu_nanos(gpu_ticks);
        entry[4] = frame_generation_ticks == 0 ? 0 : gpu_nanos(frame_generation_ticks);
        display_next_ = (display_next_ + 1) % ring;
        display_count_ = std::min(display_count_ + 1, ring);
    }

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline sdr_pipeline_ = VK_NULL_HANDLE, hdr_pipeline_ = VK_NULL_HANDLE;
    // PresentFrameGenerationPS: the frame, its HUD-less twin and the UI alpha.
    VkPipeline frame_generation_sdr_pipeline_ = VK_NULL_HANDLE, frame_generation_hdr_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkQueryPool present_queries_ = VK_NULL_HANDLE;
    double timestamp_period_ = 0;
    std::uint64_t timestamp_mask_ = 0;
    std::array<DxgiPresentDraw, 4096> present_draws_{};
    std::size_t present_count_ = 0, present_next_ = 0;
    HWND hwnd_ = nullptr;
    HMONITOR monitor_ = nullptr;
    LONG_PTR window_style_ = 0;
    bool hdr_ = false;
    bool draw_ready_ = false;
    float display_max_nits_ = 0, peak_ = 1;
    int composition_ = -1; // hardware composition flags at the last configure; -1 unknown
    ComPtr<ID3D12Resource> capture_readback_;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT capture_footprint_{};
    std::uint64_t capture_bytes_ = 0, capture_value_ = 0;
    bool capture_requested_ = false;

    // Vulkan: the host's shared device.
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    std::uint32_t queue_family_ = 0;
    PFN_vkGetMemoryWin32HandlePropertiesKHR get_memory_handle_properties_ = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR import_semaphore_ = nullptr;
    VkExternalMemoryFeatureFlags memory_features_ = 0;
    VkExternalSemaphoreFeatureFlags semaphore_features_ = 0;
    VkSemaphore vk_done_ = VK_NULL_HANDLE;    // vk_done_fence_, signalled by Vulkan
    VkSemaphore copy_done_ = VK_NULL_HANDLE;  // copy_done_fence_, signalled by D3D12

    // D3D12 and DXGI on the same adapter.
    LUID luid_{};
    ComPtr<IDXGIFactory5> factory_;
    ComPtr<ID3D12Device> d3d_;
    ComPtr<ID3D12CommandQueue> queue_;
    std::array<ComPtr<ID3D12CommandAllocator>, kRingSize> allocators_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> vk_done_fence_;
    ComPtr<ID3D12Fence> copy_done_fence_;
    HANDLE fence_event_ = nullptr;
    ComPtr<ID3D12QueryHeap> timestamps_;
    ComPtr<ID3D12Resource> timestamp_readback_;
    std::uint64_t timestamp_hz_ = 0;
    // With Streamline, swapchain_ is its proxy and swapchain_base_ the
    // interface behind it; without, both are the same swapchain.
    ComPtr<IDXGISwapChain4> swapchain_;
    ComPtr<IDXGISwapChain4> swapchain_base_;
    ComPtr<IDXGISwapChainMedia> media_;
    HANDLE latency_waitable_ = nullptr;
    bool latency_token_ = false;
    // begin_frame ran for the frame being rendered; present clears it.
    bool frame_begun_ = false;
    UINT swapchain_flags_ = 0;
    bool tearing_supported_ = false;
    std::array<ComPtr<ID3D12Resource>, kBackBufferCount> back_buffers_;
    std::array<RingImage, kRingSize> ring_;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    DxgiPresentMode mode_ = DxgiPresentMode::Fifo;

    std::uint64_t draw_value_ = 0;      // vkDone of the last recorded draw
    std::uint64_t presented_draw_ = 0;  // vkDone of the last draw copied
    std::uint32_t pending_slot_ = 0;
    std::uint64_t copy_value_ = 0;      // last copyDone signalled
    std::uint64_t submits_ = 0;
    std::array<std::uint64_t, kRingSize> frame_copy_value_{};
    std::array<bool, kRingSize> copy_time_pending_{};
    // The copy's present queued its frame generation timestamp.
    std::array<bool, kRingSize> fg_timed_{};
    DxgiPresentStats stats_;
    // The bench's display times: each copy's present number by allocator
    // slot, and entries of (present number, nanoseconds on the CPU clock, the
    // copy's begin and end and frame generation's end, 0 without it, on the
    // GPU's clock) not yet drained.
    std::array<std::uint64_t, kRingSize> frame_present_{};
    std::uint64_t presented_ = 0;
    std::uint64_t calibration_gpu_ = 0;
    std::uint64_t calibration_qpc_ = 0;
    std::chrono::steady_clock::time_point calibrated_at_{};
    double qpc_hz_ = 0;
    std::array<std::int64_t, kDisplayValues * 4096> display_{};
    std::size_t display_count_ = 0;
    std::size_t display_next_ = 0;

    // Streamline (streamline.h): its proxies of the device, the factory and
    // the queue (whose base is queue_), while it is attached.
    bool streamline_ = false;
    ComPtr<ID3D12Device> device_proxy_;
    ComPtr<IDXGIFactory2> factory_proxy_;
    ComPtr<ID3D12CommandQueue> queue_proxy_;
    // The swapchain was made with DLSS Frame Generation loaded; the setting
    // asked for it but Streamline refused to load it.
    bool frame_generation_ = false;
    bool generation_refused_ = false;
    // This frame shows the world with no screen open (dxgi_mark).
    bool gameplay_ = false;
    // The composite's frame source for this frame, and its HUD-less target.
    DxgiFrameSource source_{};
    bool source_valid_ = false;
    WorldTarget world_;
    bool world_target_stale_ = false;
    // The last composite that wrote world_, and how to wait for it.
    DxgiCompositeWait world_wait_ = nullptr;
    std::uint64_t world_written_ = 0;
    // Frames a window change has waited for frame generation to stop.
    static constexpr std::uint32_t kMaxDeferrals = 8;
    std::uint32_t deferrals_ = 0;
};

std::unique_ptr<Presenter> g_presenter;
std::string g_report;

}  // namespace

bool dxgi_start(std::uint64_t hwnd, std::uint32_t queue_family, std::uint32_t width,
    std::uint32_t height, DxgiPresentMode mode) {
    if (!dxgi_stop()) return false;
    try {
        // Keep partial initialization reachable by stop, even on allocation
        // failure. Nothing may silently release the HWND ahead of the drains.
        g_presenter = std::make_unique<Presenter>();
        if (hwnd != 0 && width != 0 && height != 0
            && g_presenter->start(reinterpret_cast<HWND>(static_cast<std::uintptr_t>(hwnd)), queue_family,
                width, height, mode)) {
            g_report = g_presenter->summary;
            return true;
        }
        g_report = g_presenter->error.empty() ? "invalid-start-arguments" : g_presenter->error;
        g_presenter->fail();
    } catch (...) {
        if (g_presenter) g_presenter->fail();
    }
    return false; // Java calls stop before creating any vanilla swapchain
}

bool dxgi_configure(std::uint32_t width, std::uint32_t height, DxgiPresentMode mode, bool hdr, float peak_nits) {
    try {
        return g_presenter && width != 0 && height != 0 && g_presenter->configure(width, height, mode, hdr, peak_nits);
    } catch (...) {
        if (g_presenter) g_presenter->fail();
        return false;
    }
}

void dxgi_open_frame() {
    if (g_presenter != nullptr) streamline::open_frame();
}

void dxgi_begin_frame(pacer::Ticks ticks) {
    if (g_presenter != nullptr) {
        try { g_presenter->begin_frame(ticks); }
        catch (...) { g_presenter->fail(); }
    }
}

bool dxgi_wait_frame_latency() {
    return g_presenter != nullptr && g_presenter->wait_frame_latency_at_acquire();
}

bool dxgi_limit_frame_rate(std::uint32_t fps) {
    return g_presenter != nullptr && !g_presenter->failed && streamline::limit_frame_rate(fps);
}

void dxgi_mark(streamline::Marker marker) {
    if (g_presenter != nullptr && !g_presenter->failed) streamline::mark(marker);
}

void dxgi_set_gameplay(bool gameplay) {
    if (g_presenter != nullptr) g_presenter->set_gameplay(gameplay);
}

bool dxgi_frame_generation_wanted() { return g_presenter != nullptr && g_presenter->frame_generation_wanted(); }

void dxgi_set_frame_source(const DxgiFrameSource* source) {
    if (g_presenter != nullptr) g_presenter->set_frame_source(source);
}

DxgiHudlessTarget dxgi_hudless_target(std::uint32_t width, std::uint32_t height, VkFormat format,
    DxgiCompositeWait wait, std::uint64_t composite_value) {
    return g_presenter != nullptr ? g_presenter->hudless_target(width, height, format, wait, composite_value)
                                  : DxgiHudlessTarget{};
}

bool dxgi_defer_window_change() { return g_presenter != nullptr && g_presenter->defer_window_change(); }

bool dxgi_record_present(VkCommandBuffer command_buffer, VkImageView source, std::uint32_t source_width,
    std::uint32_t source_height, bool source_hdr, DxgiDrawSync& sync) {
    return g_presenter != nullptr
        && g_presenter->record_present(command_buffer, source, source_width, source_height, source_hdr, sync);
}

void dxgi_cancel_draw(bool enqueued) { if (g_presenter) g_presenter->cancel_draw(enqueued); }
bool dxgi_draws_done(std::uint64_t timeout_ns, VkResult* status) {
    const VkResult result = g_presenter == nullptr ? VK_SUCCESS : g_presenter->wait_draws(timeout_ns);
    if (status != nullptr) {
        *status = result;
    }
    return result == VK_SUCCESS;
}
void dxgi_set_peak(float peak) noexcept { if (g_presenter) g_presenter->set_peak(peak); }
bool dxgi_needs_configure() { return g_presenter && g_presenter->needs_configure(); }
void dxgi_output_info(double* values) { if (g_presenter) g_presenter->output_info(values); }
bool dxgi_request_capture() { return g_presenter && g_presenter->request_capture(); }
int dxgi_write_capture(const wchar_t* path) { return g_presenter ? g_presenter->write_capture(path) : -1; }
int dxgi_read_capture(std::vector<std::uint8_t>& bytes) { return g_presenter ? g_presenter->read_capture(bytes) : -1; }
std::size_t dxgi_drain_present_draws(DxgiPresentDraw* values, std::size_t capacity) {
    return g_presenter ? g_presenter->drain_present_draws(values, capacity) : 0;
}

std::uint64_t dxgi_present() {
    if (g_presenter != nullptr) {
        try { return g_presenter->present(); }
        catch (...) { g_presenter->fail(); }
    }
    return 0;
}

std::size_t dxgi_drain_display_nanos(std::int64_t* values, std::size_t capacity_pairs) {
    return g_presenter ? g_presenter->drain_display_nanos(values, capacity_pairs) : 0;
}

bool dxgi_stop() {
    if (g_presenter != nullptr && !g_presenter->shutdown()) {
        return false;
    }
    g_presenter.reset();
    pacer::reset();
    return true;
}

bool dxgi_failed() {
    return g_presenter != nullptr && g_presenter->failed;
}

DxgiPresentStats dxgi_drain_stats() {
    return g_presenter != nullptr ? g_presenter->drain_stats() : DxgiPresentStats{};
}

std::string dxgi_report() {
    return g_presenter != nullptr && !g_presenter->error.empty() ? g_presenter->error : g_report;
}

}  // namespace renderer::present
